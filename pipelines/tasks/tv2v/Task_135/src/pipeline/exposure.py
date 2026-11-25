"""Deterministic normal-exposure measurements and candidate evaluation for Task 135."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Iterable, Mapping

import cv2
import numpy as np

from .config import (
    NORMAL_EXPOSURE_INPUT_LUMA_FLOOR,
    NORMAL_EXPOSURE_MIN_LUMA_GAIN,
    NORMAL_EXPOSURE_MIN_LUMA_RATIO,
    NORMAL_EXPOSURE_MIN_PASSING_FRAME_FRACTION,
    WINDOW_FRAMES,
)

NORMAL_EXPOSURE_MEASUREMENTS_SCHEMA = "task-135-normal-exposure-measurements/1"


def _finite_float(
    payload: Mapping[str, object],
    key: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{key} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{key} must be <= {maximum}")
    return result


def normal_exposure_thresholds() -> dict[str, object]:
    return {
        "input_luma_denominator_floor": NORMAL_EXPOSURE_INPUT_LUMA_FLOOR,
        "minimum_median_luma_ratio": NORMAL_EXPOSURE_MIN_LUMA_RATIO,
        "minimum_median_luma_gain": NORMAL_EXPOSURE_MIN_LUMA_GAIN,
        "minimum_passing_frame_fraction": (
            NORMAL_EXPOSURE_MIN_PASSING_FRAME_FRACTION
        ),
        "required_passing_frame_count": math.ceil(
            WINDOW_FRAMES * NORMAL_EXPOSURE_MIN_PASSING_FRAME_FRACTION
        ),
        "luma_definition": "opencv_bgr_to_gray_bt601_full_range_mean",
    }


def measure_mean_luma(image_bgr: np.ndarray) -> float:
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.dtype != np.uint8
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or min(image_bgr.shape[:2]) < 8
    ):
        raise ValueError("expected HxWx3 uint8 BGR image")
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


@dataclass(frozen=True)
class FrameExposureMeasurement:
    frame_offset: int
    input_mean_luma: float
    target_mean_luma: float

    @property
    def luma_gain(self) -> float:
        return self.target_mean_luma - self.input_mean_luma

    @property
    def luma_ratio(self) -> float:
        return self.target_mean_luma / max(
            self.input_mean_luma,
            NORMAL_EXPOSURE_INPUT_LUMA_FLOOR,
        )

    @property
    def passes(self) -> bool:
        return (
            self.luma_gain >= NORMAL_EXPOSURE_MIN_LUMA_GAIN
            and self.luma_ratio >= NORMAL_EXPOSURE_MIN_LUMA_RATIO
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "frame_offset": self.frame_offset,
            "input_mean_luma": self.input_mean_luma,
            "target_mean_luma": self.target_mean_luma,
            "luma_gain": self.luma_gain,
            "luma_ratio": self.luma_ratio,
            "passes_frame_thresholds": self.passes,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FrameExposureMeasurement":
        offset = payload.get("frame_offset")
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or not 0 <= offset < WINDOW_FRAMES
        ):
            raise ValueError("normal-exposure frame_offset is invalid")
        result = cls(
            frame_offset=offset,
            input_mean_luma=_finite_float(
                payload, "input_mean_luma", minimum=0.0, maximum=255.0
            ),
            target_mean_luma=_finite_float(
                payload, "target_mean_luma", minimum=0.0, maximum=255.0
            ),
        )
        expected = {
            "luma_gain": result.luma_gain,
            "luma_ratio": result.luma_ratio,
        }
        for key, value in expected.items():
            recorded = _finite_float(payload, key)
            if not math.isclose(recorded, value, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"normal-exposure {key} does not reconcile")
        if payload.get("passes_frame_thresholds") is not result.passes:
            raise ValueError("normal-exposure frame pass flag does not reconcile")
        return result


@dataclass(frozen=True)
class CandidateExposureEvaluation:
    stable_key: str
    frames: tuple[FrameExposureMeasurement, ...]
    median_input_mean_luma: float
    median_target_mean_luma: float
    median_luma_gain: float
    median_luma_ratio: float
    passing_frame_count: int

    @property
    def passing_frame_fraction(self) -> float:
        return self.passing_frame_count / WINDOW_FRAMES

    @property
    def passes(self) -> bool:
        return (
            self.median_luma_gain >= NORMAL_EXPOSURE_MIN_LUMA_GAIN
            and self.median_luma_ratio >= NORMAL_EXPOSURE_MIN_LUMA_RATIO
            and self.passing_frame_count
            >= math.ceil(
                WINDOW_FRAMES * NORMAL_EXPOSURE_MIN_PASSING_FRAME_FRACTION
            )
        )

    @property
    def failing_frame_offsets(self) -> tuple[int, ...]:
        return tuple(frame.frame_offset for frame in self.frames if not frame.passes)

    def summary_dict(self) -> dict[str, object]:
        return {
            "status": "pass" if self.passes else "fail",
            "median_input_mean_luma": self.median_input_mean_luma,
            "median_target_mean_luma": self.median_target_mean_luma,
            "median_luma_gain": self.median_luma_gain,
            "median_luma_ratio": self.median_luma_ratio,
            "passing_frame_count": self.passing_frame_count,
            "passing_frame_fraction": self.passing_frame_fraction,
            "failing_frame_offsets": list(self.failing_frame_offsets),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "stable_key": self.stable_key,
            **self.summary_dict(),
            "frames": [frame.to_dict() for frame in self.frames],
        }

    @classmethod
    def from_frames(
        cls,
        stable_key: str,
        frames: Iterable[FrameExposureMeasurement],
    ) -> "CandidateExposureEvaluation":
        if not isinstance(stable_key, str) or not stable_key:
            raise ValueError("normal-exposure stable_key must be non-empty")
        ordered = tuple(sorted(frames, key=lambda item: item.frame_offset))
        if [item.frame_offset for item in ordered] != list(range(WINDOW_FRAMES)):
            raise ValueError(
                f"{stable_key}: normal-exposure audit requires all {WINDOW_FRAMES} frames"
            )
        return cls(
            stable_key=stable_key,
            frames=ordered,
            median_input_mean_luma=float(
                statistics.median(item.input_mean_luma for item in ordered)
            ),
            median_target_mean_luma=float(
                statistics.median(item.target_mean_luma for item in ordered)
            ),
            median_luma_gain=float(
                statistics.median(item.luma_gain for item in ordered)
            ),
            median_luma_ratio=float(
                statistics.median(item.luma_ratio for item in ordered)
            ),
            passing_frame_count=sum(item.passes for item in ordered),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "CandidateExposureEvaluation":
        stable_key = payload.get("stable_key")
        rows = payload.get("frames")
        if not isinstance(stable_key, str) or not isinstance(rows, list):
            raise ValueError("invalid normal-exposure candidate row")
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"{stable_key}: invalid normal-exposure frame row")
        result = cls.from_frames(
            stable_key,
            (FrameExposureMeasurement.from_dict(row) for row in rows),
        )
        expected_floats = {
            "median_input_mean_luma": result.median_input_mean_luma,
            "median_target_mean_luma": result.median_target_mean_luma,
            "median_luma_gain": result.median_luma_gain,
            "median_luma_ratio": result.median_luma_ratio,
            "passing_frame_fraction": result.passing_frame_fraction,
        }
        for key, value in expected_floats.items():
            recorded = _finite_float(payload, key)
            if not math.isclose(recorded, value, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"{stable_key}: {key} does not reconcile")
        if payload.get("passing_frame_count") != result.passing_frame_count:
            raise ValueError(f"{stable_key}: passing_frame_count does not reconcile")
        if payload.get("status") != ("pass" if result.passes else "fail"):
            raise ValueError(f"{stable_key}: normal-exposure status does not reconcile")
        if payload.get("failing_frame_offsets") != list(
            result.failing_frame_offsets
        ):
            raise ValueError(f"{stable_key}: failing frame offsets do not reconcile")
        return result
