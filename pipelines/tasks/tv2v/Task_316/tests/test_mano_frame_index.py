"""Boundary tests for Task 316 MANO frame/parameter indexing."""

import sys
import unittest
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.mano import build_bimanual_frame_index  # noqa: E402


def parameters(frame_count):
    return {
        "poses": np.zeros((frame_count, 48)),
        "Rh": np.zeros((frame_count, 3)),
        "Th": np.zeros((frame_count, 3)),
        "shapes": np.zeros((1, 10)),
    }


class BimanualFrameIndexTest(unittest.TestCase):
    def test_indexes_both_parameter_arrays_on_sorted_union(self):
        index = build_bimanual_frame_index(
            [3, 9],
            [4, 9],
            parameters(3),
            parameters(3),
        )
        self.assertEqual(index.frames, (3, 4, 9))
        self.assertEqual(
            [(entry.left_index, entry.right_index) for entry in index.entries],
            [(0, None), (None, 1), (2, 2)],
        )

    def test_parameter_axis_can_exceed_one_hands_chosen_frame_count(self):
        index = build_bimanual_frame_index(
            [0, 1, 2],
            [0, 2],
            parameters(3),
            parameters(3),
        )
        self.assertEqual(index.entries[1].left_index, 1)
        self.assertIsNone(index.entries[1].right_index)

    def test_rejects_duplicate_unsorted_or_non_integer_frames(self):
        with self.assertRaisesRegex(ValueError, "duplicates"):
            build_bimanual_frame_index([1, 1], [1], parameters(2), parameters(1))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            build_bimanual_frame_index([2, 1], [1], parameters(2), parameters(2))
        with self.assertRaisesRegex(ValueError, "only integers"):
            build_bimanual_frame_index([1.0], [1], parameters(1), parameters(1))

    def test_rejects_parameter_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "poses has shape"):
            build_bimanual_frame_index([1, 2], [1], parameters(1), parameters(2))

    def test_rejects_non_finite_parameters(self):
        left = parameters(1)
        left["Th"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            build_bimanual_frame_index([1], [1], left, parameters(1))


if __name__ == "__main__":
    unittest.main()
