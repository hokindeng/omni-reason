from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import ZERO_SPEED_MPS
from .physics import FrameState, mask_centroid, project


MAGENTA = (255, 32, 196)
CYAN = (32, 224, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
ARROW = (255, 221, 40)
FONT = ImageFont.load_default(size=14)
OBJECT_A_LABEL = "OBJECT A"
OBJECT_B_LABEL = "OBJECT B"


def _outline(mask: np.ndarray) -> np.ndarray:
    image = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    outer = np.asarray(image.filter(ImageFilter.MaxFilter(7))) > 0
    inner = np.asarray(image.filter(ImageFilter.MinFilter(3))) > 0
    return outer & ~inner


def _text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], value: str, *, fill: tuple[int, int, int]) -> None:
    left, top, right, bottom = draw.textbbox(xy, value, font=FONT, stroke_width=1)
    draw.rectangle((left - 3, top - 2, right + 3, bottom + 2), fill=(0, 0, 0))
    draw.text(xy, value, font=FONT, fill=fill, stroke_width=1, stroke_fill=BLACK)


def _mask_anchor(mask: np.ndarray) -> np.ndarray:
    """Return a visible mask pixel nearest its centroid."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError("cannot label an empty object mask")
    centroid = np.array([float(cols.mean()), float(rows.mean())])
    points = np.column_stack((cols, rows)).astype(np.float64)
    return points[int(np.argmin(np.sum((points - centroid) ** 2, axis=1)))]


def _object_label(
    draw: ImageDraw.ImageDraw,
    anchor: np.ndarray,
    value: str,
    *,
    fill: tuple[int, int, int],
    image_size: tuple[int, int],
    prefer_below: bool,
    occupied_boxes: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Draw a direct marker, leader line, and unambiguous identity label."""
    width, height = image_size
    x, y = (int(round(float(anchor[0]))), int(round(float(anchor[1]))))
    text_bbox = draw.textbbox((0, 0), value, font=FONT, stroke_width=1)
    text_width = text_bbox[2] - text_bbox[0] + 6
    text_height = text_bbox[3] - text_bbox[1] + 4

    above = y - text_height - 14
    below = y + 14
    right = x + 16
    left = x - text_width - 16
    verticals = (below, above) if prefer_below else (above, below)
    candidates = [(horizontal, vertical) for vertical in verticals for horizontal in (right, left)]

    layouts: list[tuple[int, int, tuple[int, int, int, int]]] = []
    for candidate_x, candidate_y in candidates:
        label_x = max(4, min(candidate_x, width - text_width - 4))
        label_y = max(4, min(candidate_y, height - text_height - 4))
        box = (
            label_x - 3, label_y - 2,
            label_x + text_width - 3, label_y + text_height - 2,
        )
        if (label_x, label_y, box) not in layouts:
            layouts.append((label_x, label_y, box))

    def overlap_area(box: tuple[int, int, int, int]) -> int:
        area = 0
        for other in occupied_boxes:
            overlap_width = max(0, min(box[2], other[2] + 4) - max(box[0], other[0] - 4))
            overlap_height = max(0, min(box[3], other[3] + 4) - max(box[1], other[1] - 4))
            area += overlap_width * overlap_height
        return area

    label_x, label_y, box = min(
        enumerate(layouts), key=lambda item: (overlap_area(item[1][2]), item[0]),
    )[1]
    line_x = min(max(x, box[0]), box[2])
    line_y = min(max(y, box[1]), box[3])
    draw.line((x, y, line_x, line_y), fill=BLACK, width=5)
    draw.line((x, y, line_x, line_y), fill=fill, width=2)
    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=BLACK, outline=fill, width=3)
    _text(draw, (label_x, label_y), value, fill=fill)
    occupied_boxes.append(box)
    return box


def render_input(state: FrameState) -> Image.Image:
    pixels = state.rgb.copy()
    pixels[_outline(state.mask_a)] = MAGENTA
    pixels[_outline(state.mask_b)] = CYAN
    image = Image.fromarray(pixels, mode="RGB")
    draw = ImageDraw.Draw(image)
    occupied_boxes: list[tuple[int, int, int, int]] = []
    _object_label(
        draw, _mask_anchor(state.mask_a), OBJECT_A_LABEL,
        fill=MAGENTA, image_size=image.size, prefer_below=False,
        occupied_boxes=occupied_boxes,
    )
    _object_label(
        draw, _mask_anchor(state.mask_b), OBJECT_B_LABEL,
        fill=CYAN, image_size=image.size, prefer_below=True,
        occupied_boxes=occupied_boxes,
    )
    return image


def render_target(state: FrameState) -> Image.Image:
    image = render_input(state)
    draw = ImageDraw.Draw(image)
    anchor = (mask_centroid(state.mask_a) + mask_centroid(state.mask_b)) * 0.5
    speed = state.speed
    label = f"B relative to A: {speed:.3f} m/s"
    if speed < ZERO_SPEED_MPS:
        x, y = int(anchor[0]), int(anchor[1])
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=ARROW, width=4)
        draw.line((x - 4, y, x + 4, y), fill=ARROW, width=3)
    else:
        unit = state.relative_velocity / speed
        world_anchor = (state.position_a + state.position_b) * 0.5
        p0 = project(world_anchor, state.projection, state.camera, image.width, image.height)
        p1 = project(world_anchor + unit * 0.25, state.projection, state.camera, image.width, image.height)
        direction = p1 - p0
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            x, y = int(anchor[0]), int(anchor[1])
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=ARROW, width=4)
        else:
            direction /= norm
            length = min(115.0, max(28.0, 34.0 + 30.0 * math.log1p(speed)))
            start = anchor - direction * length * 0.5
            end = anchor + direction * length * 0.5
            draw.line((*start, *end), fill=ARROW, width=6)
            perpendicular = np.array([-direction[1], direction[0]])
            wing1 = end - direction * 17 + perpendicular * 9
            wing2 = end - direction * 17 - perpendicular * 9
            draw.polygon([tuple(end), tuple(wing1), tuple(wing2)], fill=ARROW)
    _text(draw, (12, image.height - 27), label, fill=WHITE)
    return image
