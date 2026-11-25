"""Deterministic Task 380 skeleton, direction, and behavior rendering."""

from __future__ import annotations

import math
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .config import DEFAULT_CONFIG, SKELETON_EDGES, PipelineConfig
from .pose import valid_points

BEHAVIOR_RGB = {
    "attack": (255, 70, 70),
    "investigation": (80, 220, 135),
    "mount": (205, 120, 255),
    "other": (190, 198, 210),
}


def _line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    stop: tuple[float, float],
    color: tuple[int, int, int],
    width: int,
) -> None:
    draw.line((*start, *stop), fill=(0, 0, 0), width=width + 4)
    draw.line((*start, *stop), fill=color, width=width)


def _arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    stop: tuple[float, float],
    color: tuple[int, int, int],
    width: int,
) -> None:
    dx, dy = stop[0] - start[0], stop[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 2:
        return
    _line(draw, start, stop, color, width)
    ux, uy = dx / length, dy / length
    size = max(10.0, width * 3.0)
    left = (
        stop[0] - ux * size - uy * size * 0.55,
        stop[1] - uy * size + ux * size * 0.55,
    )
    right = (
        stop[0] - ux * size + uy * size * 0.55,
        stop[1] - uy * size - ux * size * 0.55,
    )
    draw.polygon((stop, left, right), fill=(0, 0, 0))
    inset = max(2.0, width * 0.5)
    tip = (stop[0] - ux * inset, stop[1] - uy * inset)
    draw.polygon((tip, left, right), fill=color)


def _dashed_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    stop: tuple[float, float],
    color: tuple[int, int, int],
    width: int,
) -> None:
    dx, dy = stop[0] - start[0], stop[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 20:
        return
    ux, uy = dx / length, dy / length
    dash, gap = 12.0, 8.0
    position = 0.0
    while position < max(0.0, length - 16.0):
        end = min(position + dash, length - 16.0)
        _line(
            draw,
            (start[0] + ux * position, start[1] + uy * position),
            (start[0] + ux * end, start[1] + uy * end),
            color,
            width,
        )
        position += dash + gap
    _arrow(
        draw,
        (stop[0] - ux * 18.0, stop[1] - uy * 18.0),
        stop,
        color,
        width,
    )


def render_target_frame(
    frame: Image.Image,
    frame_points: Any,
    frame_scores: Any,
    behavior: str,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[Image.Image, dict[str, Any]]:
    if frame.size != (config.width, config.height):
        raise ValueError("render frame geometry differs from Task 380 config")
    if behavior not in BEHAVIOR_RGB:
        raise ValueError(f"unknown canonical behavior: {behavior}")
    image = frame.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    mouse_points = [
        valid_points(frame_points, frame_scores, mouse, config) for mouse in range(2)
    ]
    colors = (config.resident_rgb, config.intruder_rgb)
    for mouse, points in enumerate(mouse_points):
        color = colors[mouse]
        for first, second in SKELETON_EDGES:
            if first in points and second in points:
                _line(draw, points[first], points[second], color, config.line_width)
        for x, y in points.values():
            radius = config.point_radius
            draw.ellipse(
                (x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2),
                fill=(0, 0, 0),
            )
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        if 3 in points and 0 in points:
            _arrow(draw, points[3], points[0], color, config.line_width)
    if 0 in mouse_points[0] and 0 in mouse_points[1]:
        _dashed_arrow(
            draw,
            mouse_points[0][0],
            mouse_points[1][0],
            config.interaction_rgb,
            max(2, config.line_width - 1),
        )
    font = ImageFont.load_default(size=max(18, round(config.height * 0.041)))
    small = ImageFont.load_default(size=max(13, round(config.height * 0.030)))
    label = behavior.upper()
    label_box = draw.textbbox((0, 0), label, font=font, stroke_width=1)
    legend = "RESIDENT  >  INTRUDER"
    legend_box = draw.textbbox((0, 0), legend, font=small)
    box_width = max(label_box[2] - label_box[0], legend_box[2] - legend_box[0]) + 30
    box_height = (label_box[3] - label_box[1]) + (legend_box[3] - legend_box[1]) + 30
    draw.rounded_rectangle(
        (12, 12, 12 + box_width, 12 + box_height), radius=10, fill=(5, 9, 15)
    )
    draw.rectangle((12, 12, 19, 12 + box_height), fill=BEHAVIOR_RGB[behavior])
    draw.text(
        (28, 20),
        label,
        font=font,
        fill=BEHAVIOR_RGB[behavior],
        stroke_width=1,
        stroke_fill=(0, 0, 0),
    )
    draw.text(
        (28, 20 + label_box[3] - label_box[1] + 6),
        legend,
        font=small,
        fill=(235, 239, 245),
    )
    return image, {
        "behavior": behavior,
        "resident_valid_points": len(mouse_points[0]),
        "intruder_valid_points": len(mouse_points[1]),
        "resident_heading_drawn": 3 in mouse_points[0] and 0 in mouse_points[0],
        "intruder_heading_drawn": 3 in mouse_points[1] and 0 in mouse_points[1],
        "interaction_direction_drawn": 0 in mouse_points[0] and 0 in mouse_points[1],
    }
