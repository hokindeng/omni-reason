"""Regression checks for the complete-recording temporal gate."""

import copy
import unittest
from src.pipeline import config as C
from src.pipeline.pipeline import source_index_gap, select


class TemporalSelectionTests(unittest.TestCase):
    def row(self, n):
        return {
            "original_frame_count": n,
            "selected_frame_ordinals": [round(i * (n - 1) / 80) for i in range(81)],
        }

    def test_native_and_boundary(self):
        self.assertEqual(source_index_gap(self.row(81)), 1)
        self.assertEqual(source_index_gap(self.row(161)), 2)
        self.assertEqual(source_index_gap(self.row(162)), 3)
        self.assertEqual(source_index_gap(self.row(170)), 3)

    def test_density_rule_boundary(self):
        self.assertEqual(C.MAX_ORIGINAL_FRAME_COUNT, 149)

    def test_invalid_endpoints_duplicates_and_reordering(self):
        original = self.row(161)
        for at, value in [(0, 1), (80, 159), (20, 38), (20, 35)]:
            row = copy.deepcopy(original)
            row["selected_frame_ordinals"][at] = value
            with self.assertRaises(ValueError):
                source_index_gap(row)

    def test_first_n_preserves_frozen_ids(self):
        rows = [{"candidate_ordinal": i} for i in (0, 5, 9)]
        self.assertEqual(select(rows, "all", 2), rows[:2])
        self.assertEqual(select(rows, "all", None), rows)
        with self.assertRaises(ValueError):
            select(rows, "all", 0)


if __name__ == "__main__":
    unittest.main()
