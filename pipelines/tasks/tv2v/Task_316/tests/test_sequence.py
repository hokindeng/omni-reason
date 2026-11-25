"""Fail-closed tests for prepared sequence contact evidence."""

import sys
import unittest
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import CONTACT_POLICY  # noqa: E402
from src.pipeline.contact import MeshSurfaceDistance  # noqa: E402
from src.pipeline.sequence import _classify_result  # noqa: E402


def _result(distance):
    return MeshSurfaceDistance(
        signed_minimum_distance_m=distance,
        minimum_distance_m=distance,
        intersects=False,
        hand_to_object_vertex_distances_m=None,
        object_to_hand_vertex_distances_m=None,
        nearest_hand_point_object_local_m=np.zeros(3),
        nearest_object_point_object_local_m=np.zeros(3),
        nearest_hand_face_index=0,
        nearest_object_face_index=0,
        intersection_points_object_local_m=np.empty((0, 3)),
        hand_intersection_face_indices=np.empty(0, dtype=np.int64),
        object_intersection_face_indices=np.empty(0, dtype=np.int64),
    )


class SequenceEvidenceTests(unittest.TestCase):
    def test_far_preliminary_query_needs_no_directional_arrays(self):
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        hand, obj = _classify_result(_result(0.1), faces, faces, CONTACT_POLICY)
        self.assertEqual(hand.tolist(), [0])
        self.assertEqual(obj.tolist(), [0])

    def test_near_preliminary_query_without_directional_arrays_fails_closed(self):
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "lacks directional surface arrays"):
            _classify_result(_result(0.01), faces, faces, CONTACT_POLICY)


if __name__ == "__main__":
    unittest.main()
