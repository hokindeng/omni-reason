from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import segment_windows


class SegmentWindowsTest(unittest.TestCase):
    def test_unsplit_at_or_below_limit(self):
        self.assertEqual(segment_windows(10), [(0, 10)])
        self.assertEqual(segment_windows(150), [(0, 150)])

    def test_regular_81_frame_chunks(self):
        self.assertEqual(segment_windows(162), [(0, 81), (81, 162)])
        self.assertEqual(segment_windows(200), [(0, 81), (81, 200)])

    def test_short_tail_is_merged_into_previous_chunk(self):
        self.assertEqual(segment_windows(163), [(0, 81), (81, 163)])
        self.assertEqual(segment_windows(169), [(0, 81), (81, 169)])
        self.assertEqual(segment_windows(189), [(0, 81), (81, 189)])

    def test_tail_of_40_or_more_is_its_own_chunk(self):
        self.assertEqual(segment_windows(151), [(0, 81), (81, 151)])

    def test_rejects_below_minimum_and_above_source_limit(self):
        with self.assertRaises(ValueError):
            segment_windows(9)
        with self.assertRaises(ValueError):
            segment_windows(201)


if __name__ == "__main__":
    unittest.main()
