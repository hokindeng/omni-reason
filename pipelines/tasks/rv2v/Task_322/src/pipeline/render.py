from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .config import (
    MARKER_COLOR_RGB,
    MARKER_OUTLINE_RGB,
    MARKER_OUTLINE_WIDTH,
    marker_radius,
)


def draw_point_marker(frame: np.ndarray, center: tuple[int, int] | list[int]) -> np.ndarray:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("marker renderer requires one uint8 RGB frame")
    height, width = frame.shape[:2]
    x, y = int(center[0]), int(center[1])
    if not 0 <= x < width or not 0 <= y < height:
        raise ValueError("marker center lies outside the frame")
    radius = marker_radius(width, height)
    image = Image.fromarray(frame.copy())
    drawing = ImageDraw.Draw(image)
    outer_radius = radius + MARKER_OUTLINE_WIDTH
    drawing.ellipse(
        (x - outer_radius, y - outer_radius, x + outer_radius, y + outer_radius),
        fill=MARKER_OUTLINE_RGB,
    )
    drawing.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=MARKER_COLOR_RGB,
    )
    return np.asarray(image, dtype=np.uint8)


def render_query_frame(frame: np.ndarray, center: list[int]) -> np.ndarray:
    return draw_point_marker(frame, center)


def render_target_frames(
    frames: np.ndarray,
    centers: list[list[int] | None],
) -> np.ndarray:
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Target renderer requires a uint8 TxHxWx3 video")
    if len(frames) != len(centers):
        raise ValueError("Target frames and point visibility lengths differ")
    output = frames.copy()
    for index, center in enumerate(centers):
        if center is not None:
            output[index] = draw_point_marker(frames[index], center)
    return output
