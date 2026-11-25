"""Deterministic temporal-offset and cut measurements for Task 135.

The functions in this module inspect publisher frames only.  They never alter pixels used by the
renderer and deliberately fail closed when a window is static or competing offsets are too close.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .config import (
    ALIGNMENT_ANALYSIS_CENTRAL_FRACTION,
    TEMPORAL_ANALYSIS_MAX_DIMENSION,
    TEMPORAL_CUT_HISTOGRAM_DISTANCE_MIN,
    TEMPORAL_CUT_MATCH_TOLERANCE_FRAMES,
    TEMPORAL_CUT_PIXEL_DIFFERENCE_MIN,
    TEMPORAL_DESCRIPTOR_MAX_DIMENSION,
    TEMPORAL_MIN_INFORMATIVE_TRANSITIONS,
    TEMPORAL_MIN_TRANSITION_ENERGY,
    TEMPORAL_OFFSET_RADIUS,
    TEMPORAL_OFFSET_SCORE_MARGIN_MIN,
    WINDOW_FRAMES,
)

TEMPORAL_MEASUREMENTS_SCHEMA = "task-135-temporal-candidate-measurements/1"


@dataclass(frozen=True)
class OffsetScore:
    offset_frames: int
    score: float | None
    informative_transition_count: int


@dataclass(frozen=True)
class TemporalMeasurement:
    offset_scores: tuple[OffsetScore, ...]
    best_offset_frames: int | None
    zero_offset_score: float | None
    runner_up_score: float | None
    best_score_margin: float | None
    temporal_alignment_indeterminate: bool
    temporal_indeterminate_reason: str | None
    input_transition_energy_median: float
    target_transition_energy_median: float
    input_cut_offsets: tuple[int, ...]
    target_cut_offsets: tuple[int, ...]
    hard_cut_mismatch_offsets: tuple[int, ...]
    mixed_scene_offsets: tuple[int, ...]


def _validate_frame(frame: np.ndarray, label: str) -> None:
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[2] != 3
        or min(frame.shape[:2]) < 8
    ):
        raise ValueError(f"{label}: expected HxWx3 uint8 BGR image")


def _central_crop(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    crop_height = max(1, int(math.floor(height * ALIGNMENT_ANALYSIS_CENTRAL_FRACTION)))
    crop_width = max(1, int(math.floor(width * ALIGNMENT_ANALYSIS_CENTRAL_FRACTION)))
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return frame[top : top + crop_height, left : left + crop_width]


def _resize_max_dimension(frame: np.ndarray, maximum: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, maximum / max(height, width))
    if scale == 1.0:
        return frame
    size = (
        max(8, int(round(width * scale))),
        max(8, int(round(height * scale))),
    )
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _prepare_frame(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return illumination-normalized luma and a normalized HSV histogram."""

    _validate_frame(frame, "temporal frame")
    analyzed = _resize_max_dimension(
        _central_crop(frame), TEMPORAL_ANALYSIS_MAX_DIMENSION
    )
    gray = cv2.cvtColor(analyzed, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    gray = cv2.equalizeHist(gray).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(analyzed, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [8, 4, 8],
        [0, 180, 0, 256, 0, 256],
    )
    histogram = cv2.normalize(histogram, None, norm_type=cv2.NORM_L1).reshape(-1)
    return gray, histogram.astype(np.float32)


def _transition_descriptors(
    grays: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], list[float]]:
    descriptors: list[np.ndarray] = []
    energies: list[float] = []
    for previous, current in zip(grays, grays[1:]):
        difference = cv2.absdiff(previous, current)
        energy = float(np.mean(difference))
        compact = _resize_max_dimension(difference, TEMPORAL_DESCRIPTOR_MAX_DIMENSION)
        centered = compact.astype(np.float32) - float(np.mean(compact))
        norm = float(np.linalg.norm(centered))
        if norm > 0.0:
            centered /= norm
        descriptors.append(centered.reshape(-1))
        energies.append(energy)
    return descriptors, energies


def _offset_score(
    input_descriptors: Sequence[np.ndarray],
    target_descriptors: Sequence[np.ndarray],
    input_energies: Sequence[float],
    target_energies: Sequence[float],
    offset: int,
) -> OffsetScore:
    similarities: list[float] = []
    for input_index, input_descriptor in enumerate(input_descriptors):
        target_index = input_index + offset
        if not 0 <= target_index < len(target_descriptors):
            continue
        if (
            input_energies[input_index] < TEMPORAL_MIN_TRANSITION_ENERGY
            or target_energies[target_index] < TEMPORAL_MIN_TRANSITION_ENERGY
        ):
            continue
        target_descriptor = target_descriptors[target_index]
        if not np.any(input_descriptor) or not np.any(target_descriptor):
            continue
        similarities.append(float(np.dot(input_descriptor, target_descriptor)))
    score = (
        float(np.median(np.asarray(similarities, dtype=np.float64)))
        if len(similarities) >= TEMPORAL_MIN_INFORMATIVE_TRANSITIONS
        else None
    )
    return OffsetScore(
        offset_frames=offset,
        score=score,
        informative_transition_count=len(similarities),
    )


def _cut_offsets(
    grays: Sequence[np.ndarray], histograms: Sequence[np.ndarray]
) -> tuple[int, ...]:
    offsets: list[int] = []
    for frame_offset, (previous, current, previous_hist, current_hist) in enumerate(
        zip(grays, grays[1:], histograms, histograms[1:]),
        start=1,
    ):
        pixel_difference = float(np.mean(cv2.absdiff(previous, current)))
        histogram_distance = float(
            cv2.compareHist(previous_hist, current_hist, cv2.HISTCMP_BHATTACHARYYA)
        )
        if (
            pixel_difference >= TEMPORAL_CUT_PIXEL_DIFFERENCE_MIN
            and histogram_distance >= TEMPORAL_CUT_HISTOGRAM_DISTANCE_MIN
        ):
            offsets.append(frame_offset)
    return tuple(offsets)


def _cut_relationship(
    input_offsets: tuple[int, ...], target_offsets: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    unmatched_input = {
        offset
        for offset in input_offsets
        if not any(
            abs(offset - target) <= TEMPORAL_CUT_MATCH_TOLERANCE_FRAMES
            for target in target_offsets
        )
    }
    unmatched_target = {
        offset
        for offset in target_offsets
        if not any(
            abs(offset - source) <= TEMPORAL_CUT_MATCH_TOLERANCE_FRAMES
            for source in input_offsets
        )
    }
    mismatch = tuple(sorted(unmatched_input | unmatched_target))
    mixed_scene = tuple(sorted(set(input_offsets) | set(target_offsets)))
    return mismatch, mixed_scene


def measure_temporal_alignment(
    input_frames: Sequence[np.ndarray], target_frames: Sequence[np.ndarray]
) -> TemporalMeasurement:
    if len(input_frames) != WINDOW_FRAMES or len(target_frames) != WINDOW_FRAMES:
        raise ValueError(
            f"temporal measurement requires {WINDOW_FRAMES} frames per role"
        )
    if any(
        source.shape != target.shape
        for source, target in zip(input_frames, target_frames)
    ):
        raise ValueError("input and target temporal frames must have matching geometry")

    prepared_input = [_prepare_frame(frame) for frame in input_frames]
    prepared_target = [_prepare_frame(frame) for frame in target_frames]
    input_grays = [item[0] for item in prepared_input]
    target_grays = [item[0] for item in prepared_target]
    input_histograms = [item[1] for item in prepared_input]
    target_histograms = [item[1] for item in prepared_target]
    input_descriptors, input_energies = _transition_descriptors(input_grays)
    target_descriptors, target_energies = _transition_descriptors(target_grays)
    offset_scores = tuple(
        _offset_score(
            input_descriptors,
            target_descriptors,
            input_energies,
            target_energies,
            offset,
        )
        for offset in range(-TEMPORAL_OFFSET_RADIUS, TEMPORAL_OFFSET_RADIUS + 1)
    )
    valid_scores = [item for item in offset_scores if item.score is not None]
    zero_score = next(item.score for item in offset_scores if item.offset_frames == 0)
    best_offset: int | None = None
    runner_up: float | None = None
    best_margin: float | None = None
    indeterminate = True
    reason: str | None = "insufficient_temporal_motion"
    if valid_scores and zero_score is not None:
        ordered = sorted(
            valid_scores,
            key=lambda item: (
                -float(item.score),
                abs(item.offset_frames),
                item.offset_frames,
            ),
        )
        best = ordered[0]
        best_offset = best.offset_frames
        runner_up = float(ordered[1].score) if len(ordered) > 1 else None
        if runner_up is not None:
            best_margin = float(best.score) - runner_up
            if best_margin >= TEMPORAL_OFFSET_SCORE_MARGIN_MIN:
                indeterminate = False
                reason = None
            else:
                reason = "ambiguous_offset_scores"

    input_cuts = _cut_offsets(input_grays, input_histograms)
    target_cuts = _cut_offsets(target_grays, target_histograms)
    cut_mismatch, mixed_scene = _cut_relationship(input_cuts, target_cuts)
    return TemporalMeasurement(
        offset_scores=offset_scores,
        best_offset_frames=best_offset,
        zero_offset_score=zero_score,
        runner_up_score=runner_up,
        best_score_margin=best_margin,
        temporal_alignment_indeterminate=indeterminate,
        temporal_indeterminate_reason=reason,
        input_transition_energy_median=float(np.median(input_energies)),
        target_transition_energy_median=float(np.median(target_energies)),
        input_cut_offsets=input_cuts,
        target_cut_offsets=target_cuts,
        hard_cut_mismatch_offsets=cut_mismatch,
        mixed_scene_offsets=mixed_scene,
    )
