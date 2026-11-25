from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.config import FRAME_COUNT  # noqa: E402
from pipeline.media import progressive_frames  # noqa: E402


class ProgressiveFramesTest(unittest.TestCase):
    def test_stage_order_and_final_identity(self):
        source = np.zeros((512, 512, 3), dtype=np.uint8)
        transfer = np.full((512, 512, 3), 255, dtype=np.uint8)
        wanted = {0, 6, 31, 51, 80}
        frames = {
            index: frame
            for index, frame in enumerate(progressive_frames(source, transfer))
            if index in wanted
        }
        self.assertEqual(set(frames), wanted)
        self.assertTrue(np.array_equal(frames[0], source))
        self.assertTrue(np.array_equal(frames[6], source))
        self.assertGreater(int(frames[31][205, 174, 0]), 240)
        self.assertLess(int(frames[31][353, 256, 0]), 10)
        self.assertGreater(int(frames[51][205, 174, 0]), 240)
        self.assertGreater(int(frames[51][353, 256, 0]), 240)
        self.assertLess(int(frames[51][256, 24, 0]), 10)
        self.assertTrue(np.array_equal(frames[80], transfer))

    def test_every_pixel_is_monotonic(self):
        source = np.zeros((512, 512, 3), dtype=np.uint8)
        transfer = np.full((512, 512, 3), 255, dtype=np.uint8)
        previous = None
        count = 0
        for frame in progressive_frames(source, transfer):
            if previous is not None:
                self.assertTrue(np.all(frame >= previous))
            previous = frame
            count += 1
        self.assertEqual(count, FRAME_COUNT)


if __name__ == "__main__":
    unittest.main()
