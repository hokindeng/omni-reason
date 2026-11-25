from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.config import (  # noqa: E402
    DEGRADATION_STRATA,
    MIN_MEAN_EDGE_DIFFERENCE,
    MIN_PERIPHERAL_EDGE_DIFFERENCE,
    PIPELINE_VERSION,
)
from pipeline.pipeline import _apply_aberration, _difference_metrics, _radial_map  # noqa: E402


def _high_contrast_frame(height: int = 180, width: int = 320) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (25, 25, 25)
    cv2.rectangle(frame, (8, 8), (95, 82), (245, 245, 245), -1)
    cv2.rectangle(frame, (width - 105, height - 90), (width - 8, height - 8), (245, 245, 245), -1)
    cv2.line(frame, (0, height - 25), (width - 1, 25), (255, 255, 255), 5)
    return frame


def test_revised_strengths_are_ordered_and_reviewable() -> None:
    assert PIPELINE_VERSION == "0.2.0"
    magnitudes = [float(item["red_coefficient"]) for item in DEGRADATION_STRATA]
    assert magnitudes == sorted(magnitudes)
    assert magnitudes[0] >= 0.020
    assert all(float(item["blue_coefficient"]) == -float(item["red_coefficient"]) for item in DEGRADATION_STRATA)


def test_radial_map_is_identity_at_optical_center_and_moves_corners() -> None:
    map_x, map_y = _radial_map(101, 201, 0.022)
    assert abs(float(map_x[50, 100]) - 100.0) < 1e-5
    assert abs(float(map_y[50, 100]) - 50.0) < 1e-5
    assert abs(float(map_x[0, 0])) > 1.0
    assert abs(float(map_y[0, 0])) > 0.5


def test_all_strata_clear_visibility_thresholds_on_edges() -> None:
    clean = [_high_contrast_frame() for _ in range(16)]
    previous_peripheral_score = 0.0
    for stratum in DEGRADATION_STRATA:
        degraded = _apply_aberration(
            clean,
            float(stratum["red_coefficient"]),
            float(stratum["blue_coefficient"]),
        )
        metrics = _difference_metrics(clean, degraded)
        assert metrics["mean_edge_difference"] >= MIN_MEAN_EDGE_DIFFERENCE
        assert metrics["mean_peripheral_edge_difference"] >= MIN_PERIPHERAL_EDGE_DIFFERENCE
        assert metrics["mean_peripheral_edge_difference"] > previous_peripheral_score
        previous_peripheral_score = metrics["mean_peripheral_edge_difference"]
