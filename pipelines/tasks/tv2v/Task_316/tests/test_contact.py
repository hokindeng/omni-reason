"""Synthetic exact-distance tests for Task 316 contact geometry."""

import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.contact import (  # noqa: E402
    build_static_object_distance_context,
    measure_mesh_surface_distance,
)

MINIMUM_TRIANGLE_AREA_M2 = 1e-12


def measure(hand, obj):
    return measure_mesh_surface_distance(
        hand.vertices,
        hand.faces,
        obj.vertices,
        obj.faces,
        minimum_triangle_area_m2=MINIMUM_TRIANGLE_AREA_M2,
    )


class MeshSurfaceDistanceTest(unittest.TestCase):
    def test_separated_touching_and_intersecting_boxes(self):
        obj = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
        for offset, expected_distance, expected_intersection in [
            (3.0, 1.0, False),
            (2.0, 0.0, False),
            (1.5, 0.0, True),
        ]:
            hand = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
            hand.apply_translation([offset, 0.0, 0.0])
            result = measure(hand, obj)
            self.assertAlmostEqual(
                result.minimum_distance_m, expected_distance, places=12
            )
            self.assertEqual(result.intersects, expected_intersection)
            self.assertEqual(result.nearest_hand_point_object_local_m.shape, (3,))
            self.assertEqual(result.nearest_object_point_object_local_m.shape, (3,))
            self.assertFalse(result.nearest_hand_point_object_local_m.flags.writeable)
            if expected_intersection:
                self.assertGreater(len(result.intersection_points_object_local_m), 0)
            else:
                self.assertEqual(
                    result.intersection_points_object_local_m.shape, (0, 3)
                )

    def test_mesh_query_catches_intersection_missed_by_vertices(self):
        hand = trimesh.creation.box(extents=[4.0, 0.2, 0.2])
        obj = trimesh.creation.box(extents=[0.2, 4.0, 0.2])
        result = measure(hand, obj)
        self.assertTrue(result.intersects)
        self.assertEqual(result.minimum_distance_m, 0.0)
        self.assertGreater(result.hand_to_object_vertex_distances_m.min(), 1.0)
        self.assertGreater(result.object_to_hand_vertex_distances_m.min(), 1.0)

    def test_rejects_degenerate_triangle(self):
        obj = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "below minimum area"):
            measure_mesh_surface_distance(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                [[0, 1, 2]],
                obj.vertices,
                obj.faces,
                minimum_triangle_area_m2=MINIMUM_TRIANGLE_AREA_M2,
            )

    def test_reused_object_local_context_matches_world_space_query(self):
        obj = trimesh.creation.box(extents=[1.0, 2.0, 3.0])
        hand_local = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
        hand_local.apply_translation([2.0, 0.0, 0.0])
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        translation = np.array([1.0, 2.0, 3.0])
        object_world = obj.copy()
        object_world.vertices = obj.vertices @ rotation.T + translation
        hand_world = hand_local.copy()
        hand_world.vertices = hand_local.vertices @ rotation.T + translation

        direct = measure(hand_world, object_world)
        context = build_static_object_distance_context(
            obj.vertices,
            obj.faces,
            minimum_triangle_area_m2=MINIMUM_TRIANGLE_AREA_M2,
        )
        reused = context.measure(
            hand_world.vertices,
            hand_world.faces,
            rotation,
            translation,
            minimum_triangle_area_m2=MINIMUM_TRIANGLE_AREA_M2,
        )
        self.assertAlmostEqual(reused.minimum_distance_m, direct.minimum_distance_m)
        self.assertEqual(reused.intersects, direct.intersects)
        np.testing.assert_allclose(
            reused.hand_to_object_vertex_distances_m,
            direct.hand_to_object_vertex_distances_m,
        )
        np.testing.assert_allclose(
            reused.object_to_hand_vertex_distances_m,
            direct.object_to_hand_vertex_distances_m,
        )

        hand_only = context.measure(
            hand_world.vertices,
            hand_world.faces,
            rotation,
            translation,
            minimum_triangle_area_m2=MINIMUM_TRIANGLE_AREA_M2,
            include_object_to_hand=False,
        )
        self.assertIsNone(hand_only.object_to_hand_vertex_distances_m)
        np.testing.assert_allclose(
            hand_only.hand_to_object_vertex_distances_m,
            direct.hand_to_object_vertex_distances_m,
        )

        separation_only = context.measure(
            hand_world.vertices,
            hand_world.faces,
            rotation,
            translation,
            minimum_triangle_area_m2=MINIMUM_TRIANGLE_AREA_M2,
            include_hand_to_object=False,
            include_object_to_hand=False,
        )
        self.assertEqual(separation_only.minimum_distance_m, direct.minimum_distance_m)
        self.assertEqual(separation_only.intersects, direct.intersects)
        self.assertIsNone(separation_only.hand_to_object_vertex_distances_m)
        self.assertIsNone(separation_only.object_to_hand_vertex_distances_m)
        self.assertEqual(separation_only.nearest_hand_point_object_local_m.shape, (3,))
        self.assertEqual(
            separation_only.nearest_object_point_object_local_m.shape, (3,)
        )


if __name__ == "__main__":
    unittest.main()
