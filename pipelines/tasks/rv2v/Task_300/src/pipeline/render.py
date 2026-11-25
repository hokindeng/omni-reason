"""Deterministic VISOR mask and semantic-name overlay rendering."""

from __future__ import annotations

import colorsys
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    LABEL_FONT_SIZE,
    LABEL_HORIZONTAL_PADDING,
    LABEL_LEADER_WIDTH,
    LABEL_MARGIN,
    LABEL_VERTICAL_PADDING,
    MASK_ALPHA_DENOMINATOR,
    MASK_ALPHA_NUMERATOR,
    REFERENCE_SCHEMA,
)

Rectangle = tuple[int, int, int, int]


@dataclass(frozen=True)
class RenderedLabel:
    name: str
    class_id: int
    box: Rectangle
    anchor: tuple[int, int]


@dataclass(frozen=True)
class RenderedFrame:
    image: Image.Image
    changed_support: Image.Image
    labels: tuple[RenderedLabel, ...]
    mask_pixel_count: int
    min_annotation_mask_pixels: int
    max_annotation_mask_pixels: int


def class_color(class_id: int) -> tuple[int, int, int]:
    """Generate a bright deterministic RGB colour from a VISOR class ID."""

    if not isinstance(class_id, int) or class_id < 0:
        raise ValueError(f"invalid class ID: {class_id!r}")
    hue = ((class_id * 137.50776405003785) % 360.0) / 360.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.72, 0.95)
    return tuple(round(channel * 255) for channel in (red, green, blue))


def build_entity_palette(
    annotations: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Build the canonical per-clip object/label/RGB Reference."""

    identities: dict[int, str] = {}
    for annotation in annotations:
        name = annotation.get("name")
        class_id = annotation.get("class_id")
        if not isinstance(name, str) or not name or name != " ".join(name.split()):
            raise ValueError(f"invalid annotation name: {name!r}")
        if not isinstance(class_id, int) or class_id < 0:
            raise ValueError(f"invalid annotation class ID: {class_id!r}")
        previous = identities.setdefault(class_id, name)
        if previous != name:
            raise ValueError(
                f"object ID {class_id} maps to conflicting labels: {previous!r}, {name!r}"
            )
    if not identities:
        raise ValueError("entity palette requires at least one tracked object")

    def sort_key(item: tuple[int, str]) -> tuple[int, str, str, int]:
        class_id, name = item
        lower = name.casefold()
        return (
            0 if "hand" in lower or "glove" in lower else 1,
            lower,
            name,
            class_id,
        )

    return {
        "schema_version": REFERENCE_SCHEMA,
        "color_space": "sRGB",
        "mask_alpha": {
            "numerator": MASK_ALPHA_NUMERATOR,
            "denominator": MASK_ALPHA_DENOMINATOR,
        },
        "objects": [
            {
                "object_id": class_id,
                "label": name,
                "rgb": list(class_color(class_id)),
            }
            for class_id, name in sorted(identities.items(), key=sort_key)
        ],
    }


def _segments(annotation: dict[str, Any]) -> list[list[tuple[float, float]]]:
    polygons: list[list[tuple[float, float]]] = []
    for segment in annotation.get("segments", []):
        if not isinstance(segment, list) or len(segment) < 3:
            continue
        polygon: list[tuple[float, float]] = []
        for vertex in segment:
            if not isinstance(vertex, list) or len(vertex) != 2:
                raise ValueError("invalid polygon vertex")
            x, y = float(vertex[0]), float(vertex[1])
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("non-finite polygon vertex")
            polygon.append((x, y))
        polygons.append(polygon)
    if not polygons:
        raise ValueError("annotation has no renderable polygon")
    return polygons


def rasterize_annotation(annotation: dict[str, Any]) -> Image.Image:
    mask = Image.new("L", (FRAME_WIDTH, FRAME_HEIGHT), 0)
    draw = ImageDraw.Draw(mask)
    for polygon in _segments(annotation):
        draw.polygon(polygon, fill=255)
    if mask.getbbox() is None:
        raise ValueError("annotation rasterized to an empty mask")
    return mask


def _mask_area(mask: Image.Image) -> int:
    histogram = mask.histogram()
    return sum(value * count for value, count in enumerate(histogram)) // 255


def _overlap(left: Rectangle, right: Rectangle) -> bool:
    return not (
        left[2] + LABEL_MARGIN <= right[0]
        or right[2] + LABEL_MARGIN <= left[0]
        or left[3] + LABEL_MARGIN <= right[1]
        or right[3] + LABEL_MARGIN <= left[1]
    )


def _clamp_box(x: int, y: int, width: int, height: int) -> Rectangle:
    if width > FRAME_WIDTH or height > FRAME_HEIGHT:
        raise ValueError("label is larger than the output frame")
    x = min(max(0, x), FRAME_WIDTH - width)
    y = min(max(0, y), FRAME_HEIGHT - height)
    return x, y, x + width, y + height


def _candidate_boxes(
    anchor: tuple[int, int], mask_box: Rectangle, width: int, height: int
) -> Iterable[Rectangle]:
    left, top, right, bottom = mask_box
    x_center = anchor[0] - width // 2
    y_center = anchor[1] - height // 2
    proposals = (
        (left, top - height - 4),
        (left, bottom + 4),
        (right - width, top - height - 4),
        (right - width, bottom + 4),
        (x_center, top - height - 4),
        (x_center, bottom + 4),
        (left + 4, top + 4),
        (right - width - 4, bottom - height - 4),
        (x_center, y_center),
    )
    seen: set[Rectangle] = set()
    for x, y in proposals:
        box = _clamp_box(x, y, width, height)
        if box not in seen:
            seen.add(box)
            yield box


def _fallback_box(
    anchor: tuple[int, int], width: int, height: int, occupied: list[Rectangle]
) -> Rectangle:
    best: tuple[int, int, Rectangle] | None = None
    for y in range(0, FRAME_HEIGHT - height + 1, 4):
        for x in range(0, FRAME_WIDTH - width + 1, 4):
            box = (x, y, x + width, y + height)
            if any(_overlap(box, other) for other in occupied):
                continue
            center_x = x + width // 2
            center_y = y + height // 2
            distance = (center_x - anchor[0]) ** 2 + (center_y - anchor[1]) ** 2
            rank = (distance, y * FRAME_WIDTH + x, box)
            if best is None or rank < best:
                best = rank
    if best is None:
        raise ValueError("no collision-free label placement exists")
    return best[2]


def _text_color(background: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = 0.2126 * background[0] + 0.7152 * background[1] + 0.0722 * background[2]
    return (0, 0, 0) if luminance >= 145 else (255, 255, 255)


def render_frame(source: Image.Image, annotations: list[dict[str, Any]]) -> RenderedFrame:
    if source.mode != "RGB" or source.size != (FRAME_WIDTH, FRAME_HEIGHT):
        raise ValueError("source frame must be 854x480 RGB")
    if not annotations:
        raise ValueError("Task 300 requires at least one VISOR annotation per frame")

    prepared: list[tuple[dict[str, Any], Image.Image, Rectangle, int]] = []
    for annotation in annotations:
        name = annotation.get("name")
        class_id = annotation.get("class_id")
        if not isinstance(name, str) or not name or name != " ".join(name.split()):
            raise ValueError(f"invalid annotation name: {name!r}")
        if not isinstance(class_id, int) or class_id < 0:
            raise ValueError(f"invalid annotation class ID: {class_id!r}")
        mask = rasterize_annotation(annotation)
        box = mask.getbbox()
        assert box is not None
        prepared.append((annotation, mask, box, _mask_area(mask)))

    prepared.sort(
        key=lambda item: (
            int(item[0]["class_id"]),
            str(item[0]["name"]),
            item[2][0],
            item[2][1],
            -item[3],
        )
    )
    target = source.copy()
    support = Image.new("L", source.size, 0)
    support_draw = ImageDraw.Draw(support)
    alpha = round(255 * MASK_ALPHA_NUMERATOR / MASK_ALPHA_DENOMINATOR)
    union_mask = Image.new("L", source.size, 0)

    for annotation, mask, _, _ in prepared:
        colour = class_color(int(annotation["class_id"]))
        blend_mask = mask.point(lambda value: alpha if value else 0)
        target.paste(colour, (0, 0), blend_mask)
        support.paste(255, (0, 0), mask)
        union_mask.paste(255, (0, 0), mask)

    font = ImageFont.load_default(size=LABEL_FONT_SIZE)
    draw = ImageDraw.Draw(target)
    occupied: list[Rectangle] = []
    rendered_labels: list[RenderedLabel] = []

    for annotation, _, mask_box, _ in prepared:
        name = str(annotation["name"])
        class_id = int(annotation["class_id"])
        left, top, right, bottom = mask_box
        anchor = ((left + right) // 2, (top + bottom) // 2)
        text_box = font.getbbox(name)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        width = text_width + 2 * LABEL_HORIZONTAL_PADDING
        height = text_height + 2 * LABEL_VERTICAL_PADDING
        box = next(
            (
                proposal
                for proposal in _candidate_boxes(anchor, mask_box, width, height)
                if not any(_overlap(proposal, other) for other in occupied)
            ),
            None,
        )
        if box is None:
            box = _fallback_box(anchor, width, height, occupied)
        occupied.append(box)

        colour = class_color(class_id)
        label_center = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
        if not (box[0] <= anchor[0] < box[2] and box[1] <= anchor[1] < box[3]):
            draw.line((anchor, label_center), fill=colour, width=LABEL_LEADER_WIDTH)
            support_draw.line((anchor, label_center), fill=255, width=LABEL_LEADER_WIDTH)
        draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=colour)
        support_draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=255)
        text_x = box[0] + LABEL_HORIZONTAL_PADDING - text_box[0]
        text_y = box[1] + LABEL_VERTICAL_PADDING - text_box[1]
        draw.text((text_x, text_y), name, font=font, fill=_text_color(colour))
        rendered_labels.append(RenderedLabel(name, class_id, box, anchor))

    return RenderedFrame(
        image=target,
        changed_support=support,
        labels=tuple(rendered_labels),
        mask_pixel_count=_mask_area(union_mask),
        min_annotation_mask_pixels=min(item[3] for item in prepared),
        max_annotation_mask_pixels=max(item[3] for item in prepared),
    )
