from __future__ import annotations

import sys
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.media import MediaInfo  # noqa: E402
from src.pipeline.sample import (  # noqa: E402
    frozen_alignment_exclusion,
    sample_id,
    segment_windows,
)


class SegmentPolicyTest(unittest.TestCase):
    def media(self, frames: int, fps: str) -> MediaInfo:
        numerator, denominator = (int(value) for value in fps.split("/"))
        return MediaInfo(
            width=480,
            height=270,
            fps=numerator / denominator,
            fps_fraction=fps,
            num_frames=frames,
            codec="h264",
            pixel_format="yuv420p",
        )

    def test_343_frames_become_four_nearly_81_frame_clips(self) -> None:
        windows = segment_windows(self.media(343, "30/1"))
        self.assertEqual(
            [item.end_frame_exclusive - item.start_frame for item in windows],
            [86, 86, 86, 85],
        )

    def test_352_frames_become_four_equal_clips(self) -> None:
        windows = segment_windows(self.media(352, "30/1"))
        self.assertEqual(
            [item.end_frame_exclusive - item.start_frame for item in windows],
            [88, 88, 88, 88],
        )

    def test_short_source_remains_complete(self) -> None:
        windows = segment_windows(self.media(79, "25/1"))
        self.assertEqual(len(windows), 1)
        self.assertEqual((windows[0].start_frame, windows[0].end_frame_exclusive), (0, 79))

    def test_hard_limit_boundary_is_exact(self) -> None:
        self.assertEqual(len(segment_windows(self.media(90, "30/1"))), 1)
        windows = segment_windows(self.media(91, "30/1"))
        self.assertEqual(
            [item.end_frame_exclusive - item.start_frame for item in windows],
            [46, 45],
        )

    def test_windows_are_contiguous_and_bounded(self) -> None:
        windows = segment_windows(self.media(721, "30000/1001"))
        self.assertEqual(windows[0].start_frame, 0)
        self.assertEqual(windows[-1].end_frame_exclusive, 721)
        for previous, current in zip(windows, windows[1:]):
            self.assertEqual(previous.end_frame_exclusive, current.start_frame)
        self.assertTrue(all(item.end_frame_exclusive - item.start_frame <= 90 for item in windows))

    def test_sample_id_binds_source_and_segment(self) -> None:
        self.assertEqual(
            sample_id(2876, 2),
            "Task_342_atmospheric_turbulence_restoration_002876002",
        )

    def test_frozen_fps_mismatch_is_excluded_without_retiming(self) -> None:
        self.assertEqual(
            frozen_alignment_exclusion(
                1098, {"pairing_key": "train/{role}/diving_2316.mp4"}
            ),
            "publisher-fps-truncation-28-vs-28999-over-1000",
        )
        self.assertIsNone(
            frozen_alignment_exclusion(
                1099, {"pairing_key": "train/{role}/diving_2317.mp4"}
            )
        )

    def test_frozen_exclusion_fails_closed_on_inventory_drift(self) -> None:
        with self.assertRaisesRegex(ValueError, "no longer binds"):
            frozen_alignment_exclusion(1098, {"pairing_key": "unexpected"})


if __name__ == "__main__":
    unittest.main()
