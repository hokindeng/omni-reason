"""Surface-state and composed overlay tests for Task 316."""

import sys
import unittest
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.camera import CameraCalibration  # noqa: E402
from src.pipeline.config import ContactPolicy, SURFACE_PALETTE_RGB  # noqa: E402
from src.pipeline.visualization import (  # noqa: E402
    PALETTE_BGR,
    SurfaceCode,
    classify_surface_faces,
    hand_surface_codes,
    object_surface_codes,
    render_geometry_frame,
)

POLICY = ContactPolicy(contact_threshold_m=0.005, proximity_threshold_m=0.02)
FACES = np.array([[0, 1, 2], [1, 2, 3]])


def calibration():
    return CameraCalibration(
        name="test",
        width=80,
        height=60,
        intrinsic=np.array([[50.0, 0.0, 40.0], [0.0, 50.0, 30.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(4),
        rotation=np.eye(3),
        translation=np.zeros(3),
    )


class SurfaceStateTest(unittest.TestCase):
    def test_renderer_palette_is_the_frozen_prompt_rgb_palette(self):
        for code in SurfaceCode:
            self.assertEqual(
                tuple(int(value) for value in PALETTE_BGR[int(code)][::-1]),
                SURFACE_PALETTE_RGB[int(code)],
            )

    def test_threshold_boundaries_and_fcl_interior_witness(self):
        states = classify_surface_faces(
            FACES,
            [0.005, 0.006, 0.02, 0.021],
            exact_minimum_distance_m=0.0,
            nearest_face_index=1,
            intersects=True,
            intersection_face_indices=[1],
            policy=POLICY,
        )
        np.testing.assert_array_equal(states, [2, 2])
        self.assertFalse(states.flags.writeable)

        interior = classify_surface_faces(
            FACES,
            [1.0, 1.0, 1.0, 1.0],
            exact_minimum_distance_m=0.01,
            nearest_face_index=1,
            intersects=False,
            intersection_face_indices=[],
            policy=POLICY,
        )
        np.testing.assert_array_equal(interior, [0, 1])

    def test_side_and_object_overlap_codes_are_attributable(self):
        np.testing.assert_array_equal(
            hand_surface_codes("left", [0, 1, 2]),
            [SurfaceCode.LEFT, SurfaceCode.LEFT_PROXIMITY, SurfaceCode.LEFT_CONTACT],
        )
        np.testing.assert_array_equal(
            object_surface_codes([0, 1, 2, 1], [2, 0, 1, 1]),
            [
                SurfaceCode.OBJECT_RIGHT_CONTACT,
                SurfaceCode.OBJECT_LEFT_PROXIMITY,
                SurfaceCode.OBJECT_BOTH_CONTACT,
                SurfaceCode.OBJECT_BOTH_PROXIMITY,
            ],
        )

    def test_intersection_evidence_is_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "requires intersection"):
            classify_surface_faces(
                FACES,
                [1.0, 1.0, 1.0, 1.0],
                exact_minimum_distance_m=0.0,
                nearest_face_index=0,
                intersects=True,
                intersection_face_indices=[],
                policy=POLICY,
            )


class GeometryFrameTest(unittest.TestCase):
    def test_composite_includes_surface_skeleton_axes_and_preserves_background(self):
        vertices = np.array([[-0.4, -0.4, 1.0], [0.4, -0.4, 1.0], [0.0, 0.4, 1.0]])
        frame = np.full((60, 80, 3), 100, dtype=np.uint8)
        joints = np.tile([0.0, 0.0, 1.0], (21, 1))
        rendered = render_geometry_frame(
            frame,
            [(vertices, [[0, 1, 2]], [SurfaceCode.LEFT])],
            calibration(),
            left_joints_world=joints,
            object_rotation=np.eye(3),
            object_translation=np.array([0.0, 0.0, 1.0]),
        )
        self.assertGreater(np.count_nonzero(rendered.support), 0)
        np.testing.assert_array_equal(
            rendered.bgr[~rendered.support], frame[~rendered.support]
        )
        self.assertEqual(rendered.surface_codes[30, 40], SurfaceCode.LEFT)
        self.assertGreater(rendered.depth_m[30, 40], 0.0)
        self.assertFalse(rendered.xray_patch_mask.any())

    def test_contact_patch_remains_visible_through_base_surface_occlusion(self):
        near_object = np.array([[-0.4, -0.4, 1.0], [0.4, -0.4, 1.0], [0.0, 0.4, 1.0]])
        occluded_hand = near_object.copy()
        occluded_hand[:, 2] = 2.0
        frame = np.full((60, 80, 3), 100, dtype=np.uint8)
        rendered = render_geometry_frame(
            frame,
            [
                (near_object, [[0, 1, 2]], [SurfaceCode.OBJECT]),
                (occluded_hand, [[0, 1, 2]], [SurfaceCode.LEFT_CONTACT]),
            ],
            calibration(),
        )
        self.assertEqual(rendered.surface_codes[30, 40], SurfaceCode.LEFT_CONTACT)
        self.assertTrue(rendered.xray_patch_mask[30, 40])
        self.assertAlmostEqual(rendered.depth_m[30, 40], 2.0)


if __name__ == "__main__":
    unittest.main()
