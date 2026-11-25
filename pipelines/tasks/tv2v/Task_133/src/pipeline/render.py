from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import (
    GAUSSIAN_KERNEL,
    GAUSSIAN_SIGMA,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    OVERLAY_ALPHA,
    SCENE_CUT_HISTOGRAM_CORRELATION_MAX,
    SCENE_CUT_MAE_THRESHOLD,
)


@dataclass(frozen=True)
class Letterbox:
    scale: float
    width: int
    height: int
    left: int
    top: int


def round_half_up(value: float) -> int:
    return math.floor(value + 0.5)


def letterbox_for(source_width: int, source_height: int) -> Letterbox:
    if source_width <= 0 or source_height <= 0:
        raise ValueError("source geometry must be positive")
    scale = min(OUTPUT_WIDTH / source_width, OUTPUT_HEIGHT / source_height)
    width = round_half_up(source_width * scale)
    height = round_half_up(source_height * scale)
    left = (OUTPUT_WIDTH - width) // 2
    top = (OUTPUT_HEIGHT - height) // 2
    if width <= 0 or height <= 0:
        raise ValueError("letterbox content geometry is empty")
    return Letterbox(scale, width, height, left, top)


def _content_frame(frame: np.ndarray, layout: Letterbox) -> np.ndarray:
    return cv2.resize(
        frame,
        (layout.width, layout.height),
        interpolation=cv2.INTER_LANCZOS4,
    )


def _canvas(content: np.ndarray, layout: Letterbox) -> np.ndarray:
    result = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    result[
        layout.top : layout.top + layout.height,
        layout.left : layout.left + layout.width,
    ] = content
    return result


def _impulse_field(
    points: tuple[tuple[float, float], ...],
    layout: Letterbox,
) -> np.ndarray:
    impulse = np.zeros((layout.height, layout.width), dtype=np.float32)
    for x, y in points:
        mapped_x = min(
            layout.width - 1,
            max(0, round_half_up(x * layout.scale)),
        )
        mapped_y = min(
            layout.height - 1,
            max(0, round_half_up(y * layout.scale)),
        )
        impulse[mapped_y, mapped_x] = 1.0
    return impulse


def _target_content(
    source_content: np.ndarray,
    points: tuple[tuple[float, float], ...],
    layout: Letterbox,
) -> np.ndarray:
    if not points:
        return source_content.copy()
    impulse = _impulse_field(points, layout)
    saliency = cv2.GaussianBlur(
        impulse,
        (GAUSSIAN_KERNEL, GAUSSIAN_KERNEL),
        sigmaX=GAUSSIAN_SIGMA,
        sigmaY=GAUSSIAN_SIGMA,
        borderType=cv2.BORDER_REPLICATE,
    )
    maximum = float(saliency.max())
    if maximum <= 0:
        return source_content.copy()
    quantized = np.floor((saliency / maximum) * 255.0 + 0.5).astype(
        np.uint8
    )
    jet_bgr = cv2.applyColorMap(quantized, cv2.COLORMAP_JET)
    blended = np.floor(
        (1.0 - OVERLAY_ALPHA) * source_content.astype(np.float32)
        + OVERLAY_ALPHA * jet_bgr.astype(np.float32)
        + 0.5
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def _histogram(frame: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [16, 8, 8],
        [0, 180, 0, 256, 0, 256],
    )
    return cv2.normalize(
        histogram,
        None,
        alpha=1.0,
        norm_type=cv2.NORM_L1,
    )


def _is_scene_cut(earlier: np.ndarray, later: np.ndarray) -> bool:
    mean_absolute_error = float(
        np.mean(
            np.abs(
                later.astype(np.int16) - earlier.astype(np.int16)
            ),
            dtype=np.float64,
        )
    )
    if mean_absolute_error < SCENE_CUT_MAE_THRESHOLD:
        return False
    correlation = float(
        cv2.compareHist(
            _histogram(earlier),
            _histogram(later),
            cv2.HISTCMP_CORREL,
        )
    )
    return correlation <= SCENE_CUT_HISTOGRAM_CORRELATION_MAX


def render_pair(
    source_frames: tuple[np.ndarray, ...],
    points_per_frame: tuple[tuple[tuple[float, float], ...], ...],
) -> tuple[
    tuple[np.ndarray, ...],
    tuple[np.ndarray, ...],
    Letterbox,
    tuple[int, ...],
]:
    if len(source_frames) != len(points_per_frame):
        raise ValueError("source/fixation frame counts differ")
    if not source_frames:
        raise ValueError("source frame set is empty")
    source_height, source_width = source_frames[0].shape[:2]
    if any(
        frame.shape != (source_height, source_width, 3)
        or frame.dtype != np.uint8
        for frame in source_frames
    ):
        raise ValueError("source frames have inconsistent geometry/type")
    layout = letterbox_for(source_width, source_height)
    input_frames: list[np.ndarray] = []
    target_frames: list[np.ndarray] = []
    for source, points in zip(source_frames, points_per_frame):
        content = _content_frame(source, layout)
        input_frames.append(_canvas(content, layout))
        target_frames.append(
            _canvas(_target_content(content, points, layout), layout)
        )
    scene_cuts = tuple(
        index
        for index in range(1, len(input_frames))
        if _is_scene_cut(input_frames[index - 1], input_frames[index])
    )
    return (
        tuple(input_frames),
        tuple(target_frames),
        layout,
        scene_cuts,
    )
