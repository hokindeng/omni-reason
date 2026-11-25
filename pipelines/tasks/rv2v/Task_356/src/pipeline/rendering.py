"""Deterministic Task_356 RV2V Reference and relation-panel rendering."""

from __future__ import annotations

import colorsys
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import (
    HUD_BACKGROUND,
    HUD_MUTED,
    HUD_TEXT,
    PERSON_COLOR,
    REFERENCE_SCHEMA,
    RELATION_PANEL_HEIGHT,
    TRACK_COLORS,
)
from .models import Box, TrackedFrame, TrackedObservation


class CandidateExcluded(ValueError):
    """A source video cannot produce a faithful Task_356 RV2V sample."""


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def track_color(track_id: int) -> tuple[int, int, int]:
    if track_id <= 0:
        raise ValueError("track ID must be positive")
    colors = list(TRACK_COLORS)
    used = set(colors)
    index = 0
    while len(colors) < track_id:
        hue = (index * 0.618033988749895) % 1.0
        saturation = (0.66, 0.82, 0.94)[(index // 17) % 3]
        value = (0.82, 0.92, 1.0)[(index // 51) % 3]
        candidate = tuple(
            round(channel * 255)
            for channel in colorsys.hsv_to_rgb(hue, saturation, value)
        )
        index += 1
        if candidate not in used and candidate != (0, 0, 0):
            colors.append(candidate)
            used.add(candidate)
    return colors[track_id - 1]


def _clipped_box(box: Box, width: int, height: int) -> tuple[int, int, int, int] | None:
    x0 = max(0, min(width - 1, round(box.x)))
    y0 = max(0, min(height - 1, round(box.y)))
    x1 = max(0, min(width - 1, round(box.x + box.width)))
    y1 = max(0, min(height - 1, round(box.y + box.height)))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def build_object_tracks_reference(
    frames: list[TrackedFrame],
    tracking: dict[str, Any],
    *,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Build complete person/Oxx box grounding and display style without relations."""
    if not frames:
        raise ValueError("object-track Reference requires at least one frame")
    if width <= 0 or height <= 0:
        raise ValueError("object-track Reference geometry must be positive")
    tracks: dict[int, dict[str, Any]] = {}
    person_observations: list[dict[str, Any]] = []
    frame_order: list[dict[str, int]] = []
    for ordinal, frame in enumerate(frames):
        frame_order.append(
            {
                "frame_ordinal": ordinal,
                "source_frame_number": frame.source.frame_number,
            }
        )
        for box in frame.source.person_boxes:
            if _clipped_box(box, width, height) is None:
                raise CandidateExcluded(
                    "official person box does not intersect the source frame: "
                    f"{frame.source.frame_path}"
                )
            person_observations.append(
                {
                    "frame_ordinal": ordinal,
                    "source_frame_number": frame.source.frame_number,
                    "bbox_xywh": [
                        round(float(box.x), 6),
                        round(float(box.y), 6),
                        round(float(box.width), 6),
                        round(float(box.height), 6),
                    ],
                }
            )
        for item in frame.objects:
            box = item.source.bbox
            if box is None:
                raise ValueError("tracked Reference observation has no bbox")
            if _clipped_box(box, width, height) is None:
                raise CandidateExcluded(
                    "visible official object box does not intersect the source frame: "
                    f"{frame.source.frame_path}"
                )
            entry = tracks.setdefault(
                item.track_id,
                {
                    "display_id": f"O{item.track_id:02d}",
                    "class_name": item.source.class_name,
                    "display_color_rgb": list(track_color(item.track_id)),
                    "observations": [],
                },
            )
            if entry["class_name"] != item.source.class_name:
                raise ValueError("one display track contains multiple object classes")
            entry["observations"].append(
                {
                    "frame_ordinal": ordinal,
                    "source_frame_number": frame.source.frame_number,
                    "bbox_xywh": [
                        round(float(box.x), 6),
                        round(float(box.y), 6),
                        round(float(box.width), 6),
                        round(float(box.height), 6),
                    ],
                }
            )
    track_count = int(tracking["track_count"])
    if sorted(tracks) != list(range(1, track_count + 1)):
        raise ValueError("object-track Reference IDs are not continuous from O01")
    return {
        "schema_version": REFERENCE_SCHEMA,
        "coordinate_system": {
            "space": "input-video-source-pixels",
            "origin": "top-left",
            "bbox_format": "xywh",
            "width": width,
            "height": height,
        },
        "frame_order": frame_order,
        "person_display": {
            "display_id": "person",
            "class_name": "person",
            "display_color_rgb": list(PERSON_COLOR),
            "observations": person_observations,
        },
        "tracking": {
            "identity_kind": "deterministic-display-track-not-upstream-instance-id",
            "method": tracking["method"],
            "maximum_annotated_frame_gap": tracking[
                "maximum_annotated_frame_gap"
            ],
            "maximum_normalized_center_distance": tracking[
                "maximum_normalized_center_distance"
            ],
            "track_count": track_count,
            "assignment_sha256": tracking["assignment_sha256"],
        },
        "display_tracks": [tracks[track_id] for track_id in sorted(tracks)],
        "target_information_excluded": [
            "attention_relations",
            "spatial_relations",
            "contact_relations",
        ],
    }


def object_tracks_reference_bytes(reference: dict[str, Any]) -> bytes:
    return (
        json.dumps(reference, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")


def _relation_lines(item: TrackedObservation) -> list[str]:
    def triples(values: Iterable[str], *, spatial: bool = False) -> list[str]:
        rendered = [value.replace("_", " ") for value in values]
        if spatial:
            return [f"O{item.track_id:02d}:{label}:person" for label in rendered]
        return [f"person:{label}:O{item.track_id:02d}" for label in rendered]

    source = item.source
    return [
        f"O{item.track_id:02d} {source.class_name}",
        *(f"A {value}" for value in triples(source.attention)),
        *(f"S {value}" for value in triples(source.spatial, spatial=True)),
        *(f"C {value}" for value in triples(source.contact)),
    ]


def _panel_title(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    width: int,
    frame_number: int,
) -> str:
    choices = (
        f"OFFICIAL ACTION GENOME RELATIONS | FRAME {frame_number:06d}",
        f"ACTION GENOME RELATIONS | FRAME {frame_number:06d}",
        f"AG RELATIONS | FRAME {frame_number:06d}",
        f"AG | FRAME {frame_number:06d}",
    )
    for title in choices:
        bounds = draw.textbbox((0, 0), title, font=font)
        if bounds[2] - bounds[0] <= width - 24:
            return title
    raise ValueError(f"relationship-panel title cannot fit at width {width}")


def _panel_layout(
    draw: ImageDraw.ImageDraw,
    frame: TrackedFrame,
    width: int,
    height: int,
) -> dict[str, Any]:
    rows: list[tuple[int | None, list[str]]] = [
        (index, _relation_lines(item)) for index, item in enumerate(frame.objects)
    ]
    if not rows:
        rows = [(None, ["No visible official relation"])]
    horizontal_padding = 12
    column_gap = 12
    for font_size in range(16, 7, -1):
        font = _font(font_size)
        title_font = _font(font_size + 1)
        title = _panel_title(draw, title_font, width, frame.source.frame_number)
        title_bounds = draw.textbbox((0, 0), title, font=title_font)
        title_height = title_bounds[3] - title_bounds[1]
        line_height = font_size + 3
        object_gap = max(4, font_size // 2)
        layouts: list[dict[str, Any]] = []
        for columns in range(1, min(4, len(rows)) + 1):
            available_width = (
                width - 2 * horizontal_padding - column_gap * (columns - 1)
            )
            column_width = available_width // columns
            if column_width < 112:
                continue
            if any(
                draw.textlength(line, font=font) > column_width
                for _, lines in rows
                for line in lines
            ):
                continue
            groups = [rows[index::columns] for index in range(columns)]
            body_height = max(
                sum(len(lines) * line_height + object_gap for _, lines in group)
                for group in groups
            )
            panel_height = 10 + title_height + 10 + body_height + 6
            if panel_height <= height:
                layouts.append(
                    {
                        "font": font,
                        "title_font": title_font,
                        "title": title,
                        "font_size": font_size,
                        "line_height": line_height,
                        "object_gap": object_gap,
                        "groups": groups,
                        "column_width": column_width,
                        "column_gap": column_gap,
                        "horizontal_padding": horizontal_padding,
                        "body_top": 10 + title_height + 10,
                    }
                )
        if layouts:
            return min(layouts, key=lambda item: len(item["groups"]))
    raise ValueError(
        f"relationship panel cannot represent all official labels at {width}x{height}"
    )


def _draw_relation_panel(
    image: Image.Image,
    frame: TrackedFrame,
    *,
    panel_height: int,
) -> None:
    panel_width = image.width
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (0, 0, image.width - 1, panel_height - 1),
        fill=HUD_BACKGROUND[:3] + (255,),
    )
    draw.line(
        (0, panel_height - 2, image.width - 1, panel_height - 2),
        fill=HUD_MUTED + (255,),
        width=2,
    )
    layout = _panel_layout(draw, frame, panel_width, panel_height)
    draw.text(
        (layout["horizontal_padding"], 10),
        layout["title"],
        font=layout["title_font"],
        fill=HUD_TEXT + (255,),
    )
    for column_index, group in enumerate(layout["groups"]):
        x = layout["horizontal_padding"] + column_index * (
            layout["column_width"] + layout["column_gap"]
        )
        y = layout["body_top"]
        for object_index, lines in group:
            color = (
                track_color(frame.objects[object_index].track_id)
                if object_index is not None
                else HUD_MUTED
            )
            for line_index, line in enumerate(lines):
                draw.text(
                    (x, y),
                    line,
                    font=layout["font"],
                    fill=(color if line_index == 0 else HUD_TEXT) + (255,),
                )
                y += layout["line_height"]
            y += layout["object_gap"]


def render_target(
    source_path: Path, frame: TrackedFrame, destination: Path
) -> dict[str, str | int | bool]:
    source = Image.open(source_path).convert("RGBA")
    width, height = source.size
    annotated_source = source.copy()
    source_draw = ImageDraw.Draw(annotated_source)
    person_count = 0
    for person in frame.source.person_boxes:
        coordinates = _clipped_box(person, width, height)
        if coordinates is None:
            raise CandidateExcluded(
                "official person box does not intersect the source frame: "
                f"{frame.source.frame_path}"
            )
        source_draw.rectangle(coordinates, outline=PERSON_COLOR + (255,), width=2)
        person_count += 1
    for item in frame.objects:
        box = item.source.bbox
        if box is None:
            raise ValueError("tracked Reference observation has no bbox")
        coordinates = _clipped_box(box, width, height)
        if coordinates is None:
            raise CandidateExcluded(
                "visible official object box does not intersect the source frame: "
                f"{frame.source.frame_path}"
            )
        color = track_color(item.track_id)
        source_draw.rectangle(coordinates, outline=color + (255,), width=4)
        tag = f"O{item.track_id:02d} {item.source.class_name}"
        font = _font(12)
        left, top, right, bottom = source_draw.textbbox((0, 0), tag, font=font)
        tag_width = right - left + 8
        tag_height = bottom - top + 6
        x0, y0, _, _ = coordinates
        tag_y = max(0, y0 - tag_height)
        source_draw.rectangle(
            (x0, tag_y, min(width - 1, x0 + tag_width), y0),
            fill=color + (235,),
        )
        source_draw.text(
            (x0 + 4, tag_y + 2),
            tag,
            font=font,
            fill=(5, 7, 10, 255),
        )
    target = Image.new(
        "RGBA",
        (width, height + RELATION_PANEL_HEIGHT),
        HUD_BACKGROUND[:3] + (255,),
    )
    target.paste(annotated_source, (0, RELATION_PANEL_HEIGHT))
    _draw_relation_panel(target, frame, panel_height=RELATION_PANEL_HEIGHT)
    rgb = target.convert("RGB")
    destination.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(destination, format="PNG", optimize=False, compress_level=9)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return {
        "sha256": digest,
        "visible_object_count": len(frame.objects),
        "visible_person_count": person_count,
        "source_geometry_preserved": True,
        "bounding_boxes_drawn": True,
        "panel_height": RELATION_PANEL_HEIGHT,
    }
