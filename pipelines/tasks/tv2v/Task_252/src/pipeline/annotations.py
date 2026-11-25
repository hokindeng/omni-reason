"""Pure motion-state math and deterministic overlay rendering."""

from __future__ import annotations

import hashlib
import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import (
    BOX_LINE_WIDTH_PX,
    FRAME_INTERVAL_SECONDS,
    MOVING_RGB,
    SPEED_MEDIAN_WINDOW,
    STATIONARY_RGB,
    STATIONARY_THRESHOLD_MPS,
    TEXT_BACKGROUND_RGB,
    TEXT_FONT_FAMILY,
    TEXT_FONT_SHA256,
    TEXT_FONT_SIZE_PX,
    TEXT_FONT_STYLE,
    TEXT_PADDING_PX,
    TEXT_RGB,
)


@dataclass(frozen=True)
class ProjectedBox:
    center_x: float
    center_y: float
    length: float
    width: float


@dataclass(frozen=True)
class RenderAnnotation:
    track_id: str
    box: ProjectedBox
    speed_mps: float

    @property
    def moving(self) -> bool:
        return self.speed_mps >= STATIONARY_THRESHOLD_MPS

    @property
    def speed_kmh(self) -> int:
        return round_kmh(self.speed_mps)


def round_kmh(speed_mps: float) -> int:
    """Round a non-negative speed to the nearest km/h, with halves rounded up."""
    if not math.isfinite(speed_mps) or speed_mps < 0:
        raise ValueError("speed must be finite and non-negative")
    return math.floor(speed_mps * 3.6 + 0.5)


def finite_difference_speeds(
    centers_by_frame: Mapping[int, np.ndarray],
) -> dict[int, float]:
    """Use consecutive official world-frame box centers and fixed Waymo 10 Hz."""
    ordered = sorted(centers_by_frame)
    result: dict[int, float] = {}
    for position, frame_index in enumerate(ordered):
        pair: tuple[int, int] | None = None
        if position + 1 < len(ordered) and ordered[position + 1] == frame_index + 1:
            pair = (frame_index, ordered[position + 1])
        elif position > 0 and ordered[position - 1] == frame_index - 1:
            pair = (ordered[position - 1], frame_index)
        if pair is None:
            continue
        first, second = pair
        distance = float(
            np.linalg.norm(
                np.asarray(centers_by_frame[second], dtype=np.float64)
                - np.asarray(centers_by_frame[first], dtype=np.float64)
            )
        )
        result[frame_index] = distance / FRAME_INTERVAL_SECONDS
    return result


def resolve_and_smooth_track_speeds(
    metadata_by_frame: Mapping[int, float | None],
    centers_by_frame: Mapping[int, np.ndarray],
) -> tuple[dict[int, float], dict[int, str]]:
    """Prefer official speed metadata, fill gaps geometrically, then median-filter."""
    fallback = finite_difference_speeds(centers_by_frame)
    resolved: dict[int, float] = {}
    sources: dict[int, str] = {}
    for frame_index in sorted(centers_by_frame):
        metadata_speed = metadata_by_frame.get(frame_index)
        if metadata_speed is not None:
            speed = float(metadata_speed)
            source = "waymo-label-metadata"
        elif frame_index in fallback:
            speed = float(fallback[frame_index])
            source = "official-box-center-finite-difference"
        else:
            continue
        if not math.isfinite(speed) or speed < 0:
            raise ValueError("resolved speed must be finite and non-negative")
        resolved[frame_index] = speed
        sources[frame_index] = source

    if SPEED_MEDIAN_WINDOW != 3:
        raise ValueError("Task 252 contract requires a three-frame median")
    smoothed: dict[int, float] = {}
    for frame_index in sorted(resolved):
        local = [
            resolved[index]
            for index in (frame_index - 1, frame_index, frame_index + 1)
            if index in resolved
        ]
        smoothed[frame_index] = float(statistics.median(local))
    return smoothed, sources


@lru_cache(maxsize=1)
def speed_label_font() -> ImageFont.FreeTypeFont:
    """Return Matplotlib 3.6.1's pinned, scalable DejaVu Sans font."""
    font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    if not font_path.is_file():
        raise RuntimeError("Matplotlib's bundled DejaVu Sans font is unavailable")
    if hashlib.sha256(font_path.read_bytes()).hexdigest() != TEXT_FONT_SHA256:
        raise RuntimeError("Matplotlib's bundled DejaVu Sans font has an unexpected digest")
    font = ImageFont.truetype(str(font_path), size=TEXT_FONT_SIZE_PX)
    if font.getname() != (TEXT_FONT_FAMILY, TEXT_FONT_STYLE):
        raise RuntimeError("Matplotlib's bundled DejaVu Sans font has unexpected metadata")
    return font


def _text_metrics(
    draw: ImageDraw.ImageDraw, text: str
) -> tuple[int, int, tuple[int, int, int, int]]:
    font = speed_label_font()
    bounds = draw.textbbox((0, 0), text, font=font)
    return bounds[2] - bounds[0], bounds[3] - bounds[1], bounds


def _clipped_box(box: ProjectedBox, width: int, height: int) -> tuple[int, int, int, int]:
    left = max(0, math.floor(box.center_x - box.length / 2.0))
    top = max(0, math.floor(box.center_y - box.width / 2.0))
    right = min(width - 1, math.ceil(box.center_x + box.length / 2.0))
    bottom = min(height - 1, math.ceil(box.center_y + box.width / 2.0))
    if right <= left or bottom <= top:
        raise ValueError("official projected box has no drawable area")
    return left, top, right, bottom


def render_annotations(
    frame_rgb: np.ndarray,
    annotations: Iterable[RenderAnnotation],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the overlaid RGB frame and an exact pre-encode overlay mask."""
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.dtype != np.uint8:
        raise ValueError("frame must be uint8 RGB")
    height, width = frame_rgb.shape[:2]
    image = Image.fromarray(frame_rgb, mode="RGB")
    mask_image = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(image)
    mask_draw = ImageDraw.Draw(mask_image)
    for annotation in sorted(annotations, key=lambda item: item.track_id):
        box = _clipped_box(annotation.box, width, height)
        color = MOVING_RGB if annotation.moving else STATIONARY_RGB
        draw.rectangle(box, outline=color, width=BOX_LINE_WIDTH_PX)
        mask_draw.rectangle(box, outline=1, width=BOX_LINE_WIDTH_PX)

        text = f"{annotation.speed_kmh} km/h"
        text_width, text_height, text_bounds = _text_metrics(draw, text)
        label_left = min(max(0, box[0]), max(0, width - text_width - 2 * TEXT_PADDING_PX))
        label_top = max(0, box[1] - text_height - 2 * TEXT_PADDING_PX)
        label_box = (
            label_left,
            label_top,
            label_left + text_width + 2 * TEXT_PADDING_PX - 1,
            label_top + text_height + 2 * TEXT_PADDING_PX - 1,
        )
        draw.rectangle(label_box, fill=TEXT_BACKGROUND_RGB)
        mask_draw.rectangle(label_box, fill=1)
        draw.text(
            (
                label_left + TEXT_PADDING_PX - text_bounds[0],
                label_top + TEXT_PADDING_PX - text_bounds[1],
            ),
            text,
            font=speed_label_font(),
            fill=TEXT_RGB,
        )
    return np.asarray(image, dtype=np.uint8), np.asarray(mask_image, dtype=bool)
