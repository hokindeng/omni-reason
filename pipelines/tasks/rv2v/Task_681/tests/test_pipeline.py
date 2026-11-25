import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.source import INPUT_FRAMES, TARGET_FRAMES, STRIDE_FRAMES, sample_id, window_starts


class WindowContractTests(unittest.TestCase):
    def test_reference_requires_separate_endpoint_frame(self):
        self.assertEqual(list(window_starts(300)), [])
        self.assertEqual(list(window_starts(301)), [180])
        self.assertEqual(list(window_starts(600)), [180])
        self.assertEqual(list(window_starts(601)), [180, 480])

    def test_input_target_timing_and_nonoverlap(self):
        starts = list(window_starts(900))
        self.assertEqual(starts, [180, 480])
        for previous, current in zip(starts, starts[1:]):
            self.assertEqual(current - previous, STRIDE_FRAMES)
            self.assertEqual(previous + TARGET_FRAMES, current - INPUT_FRAMES)
            self.assertGreaterEqual(current - INPUT_FRAMES, 0)
            self.assertLess(current + TARGET_FRAMES, 900)

    def test_canonical_id_and_source_identity_separate(self):
        self.assertEqual(sample_id(591_383),
                         "Task_681_agibot_goal_image_conditioned_short_horizon_rollout_000591383")


if __name__ == "__main__":
    unittest.main()
