from __future__ import annotations

import sys
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.media import (  # noqa: E402
    make_split_plan,
    split_frame_from_seconds,
    validate_boundary_similarity,
)


class MediaTests(unittest.TestCase):
    def test_semantic_frame_splits_exactly(self) -> None:
        plan = make_split_plan(150, 60)
        self.assertEqual((plan.split_frame, plan.input_frames, plan.target_frames), (60, 60, 90))

    def test_marker_seconds_map_to_first_target_frame(self) -> None:
        self.assertEqual(split_frame_from_seconds(2.5), 75)

    def test_duration_safety_bounds_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            make_split_plan(47, 24)
        with self.assertRaises(ValueError):
            make_split_plan(901, 450)
        with self.assertRaises(ValueError):
            make_split_plan(150, 10)

    def test_boundary_similarity_accepts_only_tiny_codec_drift(self) -> None:
        validate_boundary_similarity({
            "mean_absolute_rgb_delta": 0.01,
            "changed_channel_fraction": 0.001,
            "large_change_channel_fraction": 0.0001,
        })
        with self.assertRaises(ValueError):
            validate_boundary_similarity({
                "mean_absolute_rgb_delta": 0.2,
                "changed_channel_fraction": 0.001,
                "large_change_channel_fraction": 0.0001,
            })


if __name__ == "__main__":
    unittest.main()
