from __future__ import annotations

import unittest

from src.pipeline.signals import overflow_status


class OverflowStatusTest(unittest.TestCase):
    def test_threshold_boundaries(self) -> None:
        self.assertEqual(overflow_status(0.0), "SAFE")
        self.assertEqual(overflow_status(0.699999), "SAFE")
        self.assertEqual(overflow_status(0.70), "WATCH")
        self.assertEqual(overflow_status(0.849999), "WATCH")
        self.assertEqual(overflow_status(0.85), "NEAR_FULL")
        self.assertEqual(overflow_status(0.999999), "NEAR_FULL")
        self.assertEqual(overflow_status(1.0), "OVERFLOW")


if __name__ == "__main__":
    unittest.main()
