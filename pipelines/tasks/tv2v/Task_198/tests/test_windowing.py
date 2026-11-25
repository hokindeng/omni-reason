from __future__ import annotations

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import SourceRecord, build_candidates, logical_inventory, plan_source_windows


def record(frames: int, source_id: str = "source") -> SourceRecord:
    return SourceRecord(
        split="train_00",
        source_video_id=source_id,
        relative_path=f"bdd100k/videos/train/{source_id}.mov",
        sha256=("0" * 63) + "1",
        source_bytes=1,
        decoded_frames=frames,
        r_frame_rate="30/1",
        rotation=90,
        pixel_format="yuv420p",
        encoded_width=720,
        encoded_height=1280,
    )


class WindowingTests(unittest.TestCase):
    def test_balanced_windows_cover_every_frame_once(self) -> None:
        for frames in [1, 40, 41, 80, 81, 82, 1217, 1845]:
            with self.subTest(frames=frames):
                windows = plan_source_windows(frames)
                self.assertEqual(windows[0][0], 0)
                self.assertEqual(windows[-1][1], frames)
                self.assertTrue(
                    all(left[1] == right[0] for left, right in zip(windows, windows[1:]))
                )
                self.assertEqual(sum(end - start for start, end in windows), frames)
                lengths = [end - start for start, end in windows]
                self.assertLessEqual(max(lengths) - min(lengths), 1)

    def test_known_source_lengths_remain_near_81_without_short_tail(self) -> None:
        expected = {
            313: Counter({78: 3, 79: 1}),
            1217: Counter({81: 13, 82: 2}),
            1845: Counter({80: 18, 81: 5}),
        }
        for frames, expected_counts in expected.items():
            observed = Counter(end - start for start, end in plan_source_windows(frames))
            self.assertEqual(observed, expected_counts)

    def test_candidate_identity_binds_source_window(self) -> None:
        candidates = build_candidates([record(313)])
        logical, first_digest = logical_inventory(candidates)
        self.assertEqual(len(candidates), 4)
        self.assertEqual([item["ordinal"] for item in logical], [0, 1, 2, 3])
        self.assertEqual(logical[0]["frame_start_inclusive"], 0)
        self.assertEqual(logical[-1]["frame_end_exclusive"], 313)
        self.assertEqual(len({json.dumps(item, sort_keys=True) for item in logical}), 4)
        self.assertEqual(logical_inventory(candidates)[1], first_digest)

    def test_invalid_frame_count_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            plan_source_windows(0)


if __name__ == "__main__":
    unittest.main()
