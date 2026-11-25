"""OpenCV measurement primitives for Task 135 paired frames.

These functions measure media but never alter emitted samples. Candidate inclusion remains in
``quality.py`` so acceptance logic is deterministic and independently testable.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError as exc:  # pragma: no cover - exercised by dependency preflight
    raise ImportError(
        "Task 135 pixel measurement requires the pinned requirements.txt environment"
    ) from exc

from .config import (
    ALIGNMENT_ANALYSIS_CENTRAL_FRACTION,
    ALIGNMENT_ANALYSIS_MAX_DIMENSION,
    ALIGNMENT_LOCAL_GRID_COLUMNS,
    ALIGNMENT_LOCAL_GRID_ROWS,
    ALIGNMENT_PHASE_RESPONSE_MIN,
    ALIGNMENT_TEXTURE_GRADIENT_RMS_MIN,
    SDSD_CLIPPED_RGB_THRESHOLD,
)

SPATIAL_MEASUREMENTS_SCHEMA = "task-135-spatial-frame-measurements/3"


@dataclass(frozen=True)
class AlignmentMeasurement:
    global_displacement_px: float
    global_phase_response: float
    local_median_displacement_px: float | None
    local_p95_displacement_px: float | None
    textured_cell_count: int
    textured_quadrant_count: int
    analysis_scale: float


@dataclass(frozen=True)
class OverexposureMeasurement:
    clipped_rgb_fraction: float
    largest_clipped_component_fraction: float
    analyzed_pixel_count: int


def decode_image_file(path: Path) -> "np.ndarray":
    payload = np.fromfile(path, dtype=np.uint8)
    return decode_image_bytes(payload.tobytes(), label=path.name)


def decode_image_bytes(payload: bytes, *, label: str = "image") -> "np.ndarray":
    encoded = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"{label}: OpenCV image decode failed")
    _validate_bgr8(image, label)
    return image


def _validate_bgr8(image: "np.ndarray", label: str) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.shape[0] < 8
        or image.shape[1] < 8
    ):
        raise ValueError(f"{label}: expected HxWx3 uint8 BGR image")


def _central_crop(image: "np.ndarray", fraction: float) -> "np.ndarray":
    height, width = image.shape[:2]
    crop_height = max(1, int(math.floor(height * fraction)))
    crop_width = max(1, int(math.floor(width * fraction)))
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return image[top : top + crop_height, left : left + crop_width]


def _histogram_match(source: "np.ndarray", reference: "np.ndarray") -> "np.ndarray":
    source_hist = np.bincount(source.ravel(), minlength=256).cumsum()
    reference_hist = np.bincount(reference.ravel(), minlength=256).cumsum()
    source_quantiles = source_hist / source_hist[-1]
    reference_quantiles = reference_hist / reference_hist[-1]
    lookup = np.interp(source_quantiles, reference_quantiles, np.arange(256)).astype(
        np.uint8
    )
    return lookup[source]


@functools.lru_cache(maxsize=32)
def _hanning(width: int, height: int) -> "np.ndarray":
    return cv2.createHanningWindow((width, height), cv2.CV_32F)


def _analysis_pair(
    input_bgr: "np.ndarray", target_bgr: "np.ndarray"
) -> tuple["np.ndarray", "np.ndarray", float]:
    _validate_bgr8(input_bgr, "input")
    _validate_bgr8(target_bgr, "target")
    if input_bgr.shape != target_bgr.shape:
        raise ValueError("input and target geometry differ")
    input_gray = cv2.cvtColor(input_bgr, cv2.COLOR_BGR2GRAY)
    target_gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
    input_gray = _central_crop(input_gray, ALIGNMENT_ANALYSIS_CENTRAL_FRACTION)
    target_gray = _central_crop(target_gray, ALIGNMENT_ANALYSIS_CENTRAL_FRACTION)
    max_dimension = max(input_gray.shape)
    scale = min(1.0, ALIGNMENT_ANALYSIS_MAX_DIMENSION / max_dimension)
    if scale < 1.0:
        size = (
            max(8, int(round(input_gray.shape[1] * scale))),
            max(8, int(round(input_gray.shape[0] * scale))),
        )
        input_gray = cv2.resize(input_gray, size, interpolation=cv2.INTER_AREA)
        target_gray = cv2.resize(target_gray, size, interpolation=cv2.INTER_AREA)
    matched = _histogram_match(input_gray, target_gray)
    return matched.astype(np.float32), target_gray.astype(np.float32), scale


def _texture_gradient_rms(image: "np.ndarray") -> float:
    gradient_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(np.mean(gradient_x**2 + gradient_y**2)))


def measure_alignment(
    input_bgr: "np.ndarray", target_bgr: "np.ndarray"
) -> AlignmentMeasurement:
    input_gray, target_gray, scale = _analysis_pair(input_bgr, target_bgr)
    height, width = input_gray.shape
    global_shift, global_response = cv2.phaseCorrelate(
        input_gray, target_gray, _hanning(width, height)
    )
    global_displacement = math.hypot(*global_shift) / scale
    local_displacements: list[float] = []
    covered_quadrants: set[int] = set()
    for grid_y in range(ALIGNMENT_LOCAL_GRID_ROWS):
        top = (grid_y * height) // ALIGNMENT_LOCAL_GRID_ROWS
        bottom = ((grid_y + 1) * height) // ALIGNMENT_LOCAL_GRID_ROWS
        for grid_x in range(ALIGNMENT_LOCAL_GRID_COLUMNS):
            left = (grid_x * width) // ALIGNMENT_LOCAL_GRID_COLUMNS
            right = ((grid_x + 1) * width) // ALIGNMENT_LOCAL_GRID_COLUMNS
            input_cell = input_gray[top:bottom, left:right]
            target_cell = target_gray[top:bottom, left:right]
            if min(input_cell.shape) < 8:
                continue
            if (
                _texture_gradient_rms(input_cell) < ALIGNMENT_TEXTURE_GRADIENT_RMS_MIN
                or _texture_gradient_rms(target_cell)
                < ALIGNMENT_TEXTURE_GRADIENT_RMS_MIN
            ):
                continue
            cell_height, cell_width = input_cell.shape
            shift, response = cv2.phaseCorrelate(
                input_cell,
                target_cell,
                _hanning(cell_width, cell_height),
            )
            if response < ALIGNMENT_PHASE_RESPONSE_MIN:
                continue
            local_displacements.append(math.hypot(*shift) / scale)
            covered_quadrants.add(
                (0 if grid_y < ALIGNMENT_LOCAL_GRID_ROWS / 2 else 2)
                + (0 if grid_x < ALIGNMENT_LOCAL_GRID_COLUMNS / 2 else 1)
            )
    if local_displacements:
        local_median = float(np.median(local_displacements))
        local_p95 = float(np.percentile(local_displacements, 95))
    else:
        local_median = None
        local_p95 = None
    return AlignmentMeasurement(
        global_displacement_px=float(global_displacement),
        global_phase_response=float(global_response),
        local_median_displacement_px=local_median,
        local_p95_displacement_px=local_p95,
        textured_cell_count=len(local_displacements),
        textured_quadrant_count=len(covered_quadrants),
        analysis_scale=scale,
    )


def measure_sdsd_overexposure(
    target_bgr: "np.ndarray",
) -> OverexposureMeasurement:
    _validate_bgr8(target_bgr, "target")
    analyzed = _central_crop(target_bgr, ALIGNMENT_ANALYSIS_CENTRAL_FRACTION)
    clipped = np.all(analyzed >= SDSD_CLIPPED_RGB_THRESHOLD, axis=2).astype(np.uint8)
    analyzed_pixels = int(clipped.size)
    clipped_pixels = int(clipped.sum())
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        clipped, connectivity=8
    )
    if component_count <= 1:
        largest_component = 0
    else:
        largest_component = int(stats[1:, cv2.CC_STAT_AREA].max())
    return OverexposureMeasurement(
        clipped_rgb_fraction=clipped_pixels / analyzed_pixels,
        largest_clipped_component_fraction=(largest_component / analyzed_pixels),
        analyzed_pixel_count=analyzed_pixels,
    )
