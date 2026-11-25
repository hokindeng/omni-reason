"""Pure motion helpers used by the renderer and contract tests."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from .config import FRICTION_LEVELS


def friction_level(coefficient: float) -> str:
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("friction coefficient must be finite and non-negative")
    return next(label for upper, label in FRICTION_LEVELS if coefficient < upper)


def uniform_indices(frame_count: int, output_count: int) -> list[int]:
    if frame_count < 1 or output_count < 1:
        raise ValueError("frame counts must be positive")
    if frame_count < output_count:
        raise ValueError("source must contain at least the requested output frames")
    if output_count == 1:
        return [0]
    return [round(index * (frame_count - 1) / (output_count - 1)) for index in range(output_count)]


def aligned_position_indices(
    video_frame_count: int, position_frame_count: int, video_indices: Sequence[int]
) -> list[int]:
    """Endpoint-align the pinned simulator timeline, allowing its known one-frame export skew."""
    if video_frame_count < 2 or position_frame_count < 2:
        raise ValueError("video and position timelines require at least two frames")
    if abs(video_frame_count - position_frame_count) > 1:
        raise ValueError("position/video frame-count mismatch exceeds one frame")
    if any(index < 0 or index >= video_frame_count for index in video_indices):
        raise ValueError("video index outside timeline")
    return [
        round(index * (position_frame_count - 1) / (video_frame_count - 1))
        for index in video_indices
    ]


def finite_differences(
    points: Sequence[Sequence[float]], fps: float
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    if fps <= 0 or not points:
        raise ValueError("positive fps and at least one point are required")
    return finite_differences_at_times(
        points, [index / fps for index in range(len(points))]
    )


def finite_differences_at_times(
    points: Sequence[Sequence[float]], times: Sequence[float]
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    if not points or len(points) != len(times):
        raise ValueError("points and times must be non-empty and equal length")
    parsed = [(float(point[0]), float(point[1])) for point in points]
    parsed_times = [float(value) for value in times]
    if any(right <= left for left, right in zip(parsed_times, parsed_times[1:])):
        raise ValueError("times must be strictly increasing")

    def derivative(values: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(values) == 1:
            return [(0.0, 0.0)]
        output: list[tuple[float, float]] = []
        for index in range(len(values)):
            left = max(0, index - 1)
            right = min(len(values) - 1, index + 1)
            scale = 1.0 / (parsed_times[right] - parsed_times[left])
            output.append(
                ((values[right][0] - values[left][0]) * scale,
                 (values[right][1] - values[left][1]) * scale)
            )
        return output

    velocity = derivative(parsed)
    return velocity, derivative(velocity)


def magnitudes(vectors: Iterable[Sequence[float]]) -> list[float]:
    return [math.hypot(float(vector[0]), float(vector[1])) for vector in vectors]


def smooth_points(
    points: Sequence[Sequence[float]], passes: int = 2
) -> list[tuple[float, float]]:
    """Zero-phase local-linear smoothing that preserves constant image velocity."""
    if not points:
        raise ValueError("at least one point is required")
    if passes < 0:
        raise ValueError("passes must be non-negative")
    values = np.asarray(
        [(float(point[0]), float(point[1])) for point in points], dtype=np.float64
    )
    if len(values) < 3 or passes == 0:
        return [tuple(row) for row in values]
    for _ in range(passes):
        sample_count = min(5, len(values))
        smoothed = np.empty_like(values)
        for index in range(len(values)):
            start = min(max(0, index - sample_count // 2), len(values) - sample_count)
            stop = start + sample_count
            offsets = np.arange(start, stop, dtype=np.float64) - index
            design = np.column_stack((np.ones_like(offsets), offsets))
            coefficients, *_ = np.linalg.lstsq(design, values[start:stop], rcond=None)
            smoothed[index] = coefficients[0]
        values = smoothed
    return [tuple(row) for row in values]


def local_polynomial_motion(
    points: Sequence[Sequence[float]],
    times: Sequence[float],
    window: int = 7,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Estimate stable velocity/acceleration with a local quadratic fit."""
    if not points or len(points) != len(times):
        raise ValueError("points and times must be non-empty and equal length")
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer of at least three")
    parsed = np.asarray(
        [(float(point[0]), float(point[1])) for point in points], dtype=np.float64
    )
    parsed_times = np.asarray([float(value) for value in times], dtype=np.float64)
    if np.any(np.diff(parsed_times) <= 0):
        raise ValueError("times must be strictly increasing")
    if len(parsed) < 3:
        return finite_differences_at_times(points, times)

    sample_count = min(window, len(parsed))
    velocity: list[tuple[float, float]] = []
    acceleration: list[tuple[float, float]] = []
    for index in range(len(parsed)):
        start = min(max(0, index - sample_count // 2), len(parsed) - sample_count)
        stop = start + sample_count
        offsets = parsed_times[start:stop] - parsed_times[index]
        design = np.column_stack(
            (np.ones_like(offsets), offsets, 0.5 * offsets * offsets)
        )
        distances = np.abs(np.arange(start, stop) - index)
        weights = 1.0 / (1.0 + distances)
        weighted_design = design * np.sqrt(weights)[:, None]
        weighted_points = parsed[start:stop] * np.sqrt(weights)[:, None]
        coefficients, *_ = np.linalg.lstsq(weighted_design, weighted_points, rcond=None)
        velocity.append((float(coefficients[1, 0]), float(coefficients[1, 1])))
        acceleration.append((float(coefficients[2, 0]), float(coefficients[2, 1])))
    return velocity, acceleration


def extract_position_series(value: object) -> list[tuple[float, float]]:
    """Accept the pinned release's list/dict position encodings without guessing units."""
    rows: object = value
    if isinstance(value, dict):
        for key in ("positions", "frames", "trajectory", "data"):
            if isinstance(value.get(key), list):
                rows = value[key]
                break
        else:
            if value and all(isinstance(key, str) and key.isdecimal() for key in value):
                indices = sorted(int(key) for key in value)
                if indices != list(range(len(indices))):
                    raise ValueError("position frame indices are not contiguous from zero")
                rows = [value[str(index)] for index in indices]
    if not isinstance(rows, list):
        raise ValueError("position JSON does not contain a frame list")
    result: list[tuple[float, float]] = []
    for row in rows:
        candidate: object = row
        if isinstance(row, dict):
            for key in ("position", "pos", "location", "center"):
                if key in row:
                    candidate = row[key]
                    break
        if isinstance(candidate, dict):
            candidate = [candidate.get("x"), candidate.get("y")]
        if not isinstance(candidate, (list, tuple)) or len(candidate) < 2:
            raise ValueError("position frame lacks two coordinates")
        result.append((float(candidate[0]), float(candidate[1])))
    if not result:
        raise ValueError("position series is empty")
    return result
