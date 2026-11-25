"""Licensed-file-free tests for strict MANO reconstruction boundaries."""

import sys
import unittest
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.mano import (  # noqa: E402
    BimanualFrameIndex,
    FrameParameterIndex,
    MANO_FACE_COUNT,
    MANO_JOINT_COUNT,
    MANO_VERTEX_COUNT,
    ManoMeshSequence,
    reconstruct_mano_mesh_sequence,
    rigidly_align_mano_to_official_keypoints,
)


def parameters(frame_count):
    return {
        "poses": np.zeros((frame_count, 48)),
        "Rh": np.zeros((frame_count, 3)),
        "Th": np.zeros((frame_count, 3)),
        "shapes": np.zeros((1, 10)),
    }


class FakeManoModel:
    def __init__(self):
        self.faces = np.tile(np.array([[0, 1, 2]], dtype=np.int64), (MANO_FACE_COUNT, 1))
        self.calls = []

    def __call__(self, *, return_verts, return_tensor, **values):
        self.calls.append((return_verts, return_tensor, values))
        frame_count = values["poses"].shape[0]
        point_count = MANO_VERTEX_COUNT if return_verts else MANO_JOINT_COUNT
        return np.zeros((frame_count, point_count, 3), dtype=np.float32)


class ManoReconstructionTest(unittest.TestCase):
    def test_reconstructs_vertices_joints_and_side_specific_faces(self):
        model = FakeManoModel()
        result = reconstruct_mano_mesh_sequence("left", parameters(3), model)

        self.assertEqual(result.side, "left")
        self.assertEqual(result.vertices.shape, (3, MANO_VERTEX_COUNT, 3))
        self.assertEqual(result.joints.shape, (3, MANO_JOINT_COUNT, 3))
        self.assertEqual(result.faces.shape, (MANO_FACE_COUNT, 3))
        self.assertFalse(result.vertices.flags.writeable)
        self.assertFalse(result.joints.flags.writeable)
        self.assertFalse(result.faces.flags.writeable)
        self.assertEqual([call[:2] for call in model.calls], [(True, False), (False, False)])
        self.assertTrue(all(call[2]["poses"].dtype == np.float32 for call in model.calls))

    def test_rejects_wrong_output_shape(self):
        def wrong_shape(**_):
            return np.zeros((1, 1, 3))

        with self.assertRaisesRegex(ValueError, "vertices with shape"):
            reconstruct_mano_mesh_sequence("left", parameters(1), wrong_shape)

    def test_rejects_non_finite_output(self):
        class NonFiniteModel(FakeManoModel):
            def __call__(self, *, return_verts, return_tensor, **values):
                result = super().__call__(
                    return_verts=return_verts,
                    return_tensor=return_tensor,
                    **values,
                )
                result[0, 0, 0] = np.nan
                return result

        with self.assertRaisesRegex(ValueError, "non-finite geometry"):
            reconstruct_mano_mesh_sequence("right", parameters(1), NonFiniteModel())

    def test_rejects_invalid_side_or_face_topology(self):
        with self.assertRaisesRegex(ValueError, "left or right"):
            reconstruct_mano_mesh_sequence("unknown", parameters(1), FakeManoModel())

        model = FakeManoModel()
        model.faces[0, 2] = MANO_VERTEX_COUNT
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            reconstruct_mano_mesh_sequence("left", parameters(1), model)

    def test_rigid_alignment_moves_vertices_and_joints_without_scaling(self):
        joints = np.zeros((1, MANO_JOINT_COUNT, 3), dtype=np.float64)
        joints[0, :, 0] = np.linspace(0.0, 0.10, MANO_JOINT_COUNT)
        joints[0, :, 1] = np.linspace(0.02, 0.08, MANO_JOINT_COUNT) ** 2
        joints[0, :, 2] = np.linspace(-0.03, 0.04, MANO_JOINT_COUNT)
        vertices = np.tile(joints[:, :1], (1, MANO_VERTEX_COUNT, 1))
        faces = np.tile(
            np.array([[0, 1, 2]], dtype=np.int64), (MANO_FACE_COUNT, 1)
        )
        mesh = ManoMeshSequence("left", vertices, joints, faces)
        angle = np.deg2rad(6.0)
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        translation = np.array([0.005, -0.005, 0.005])
        official = np.zeros((1, MANO_JOINT_COUNT, 4), dtype=np.float64)
        official[0, :, :3] = joints[0] @ rotation.T + translation
        official[0, :, 3] = 1.0
        index = BimanualFrameIndex((FrameParameterIndex(0, 0, None),))

        aligned, audit = rigidly_align_mano_to_official_keypoints(
            "left", mesh, index, official
        )

        np.testing.assert_allclose(aligned.joints[0], official[0, :, :3], atol=1e-10)
        before = np.linalg.norm(vertices[0, 0] - vertices[0, 1])
        after = np.linalg.norm(aligned.vertices[0, 0] - aligned.vertices[0, 1])
        self.assertAlmostEqual(before, after)
        self.assertLess(audit.aligned_p95_error_mm, 1e-6)
        self.assertGreater(audit.raw_median_error_mm, 1.0)
        self.assertEqual(audit.kabsch_frame_count, 1)
        self.assertEqual(audit.identity_frame_count, 0)
        self.assertFalse(aligned.vertices.flags.writeable)
        self.assertFalse(aligned.joints.flags.writeable)

    def test_rigid_alignment_keeps_identity_when_other_fits_worsen_p95(self):
        joints = np.zeros((1, MANO_JOINT_COUNT, 3), dtype=np.float64)
        joints[0, :, 0] = np.linspace(0.0, 0.10, MANO_JOINT_COUNT)
        joints[0, :, 1] = np.linspace(-0.04, 0.07, MANO_JOINT_COUNT) ** 2
        joints[0, :, 2] = np.linspace(-0.03, 0.04, MANO_JOINT_COUNT)
        vertices = np.tile(joints[:, :1], (1, MANO_VERTEX_COUNT, 1))
        faces = np.tile(
            np.array([[0, 1, 2]], dtype=np.int64), (MANO_FACE_COUNT, 1)
        )
        mesh = ManoMeshSequence("left", vertices, joints, faces)
        official = np.zeros((1, MANO_JOINT_COUNT, 4), dtype=np.float64)
        official[0, :, :3] = joints[0]
        official[0, -1, 0] += 0.2
        official[0, :, 3] = 1.0
        index = BimanualFrameIndex((FrameParameterIndex(0, 0, None),))

        _, audit = rigidly_align_mano_to_official_keypoints(
            "left", mesh, index, official
        )

        self.assertEqual(audit.identity_frame_count, 1)
        self.assertEqual(audit.translation_frame_count, 0)
        self.assertEqual(audit.kabsch_frame_count, 0)

    def test_rigid_alignment_rejects_excessive_joint_displacement(self):
        joints = np.zeros((1, MANO_JOINT_COUNT, 3), dtype=np.float64)
        joints[0, :, 0] = np.linspace(0.0, 0.10, MANO_JOINT_COUNT)
        joints[0, :, 1] = np.linspace(-0.04, 0.07, MANO_JOINT_COUNT) ** 2
        joints[0, :, 2] = np.linspace(-0.03, 0.04, MANO_JOINT_COUNT)
        vertices = np.tile(joints[:, :1], (1, MANO_VERTEX_COUNT, 1))
        faces = np.tile(
            np.array([[0, 1, 2]], dtype=np.int64), (MANO_FACE_COUNT, 1)
        )
        mesh = ManoMeshSequence("left", vertices, joints, faces)
        official = np.zeros((1, MANO_JOINT_COUNT, 4), dtype=np.float64)
        official[0, :, :3] = joints[0] + np.array([0.05, 0.0, 0.0])
        official[0, :, 3] = 1.0
        index = BimanualFrameIndex((FrameParameterIndex(0, 0, None),))

        aligned, audit = rigidly_align_mano_to_official_keypoints(
            "left", mesh, index, official
        )

        np.testing.assert_array_equal(aligned.joints, joints)
        self.assertEqual(audit.identity_frame_count, 1)
        self.assertEqual(audit.maximum_joint_displacement_mm, 0.0)

    def test_rigid_alignment_rejects_excessive_rotation(self):
        joints = np.zeros((1, MANO_JOINT_COUNT, 3), dtype=np.float64)
        coordinates = np.linspace(-0.01, 0.01, MANO_JOINT_COUNT)
        joints[0, :, 0] = coordinates
        joints[0, :, 1] = coordinates**2 - np.mean(coordinates**2)
        joints[0, :, 2] = np.sin(np.linspace(0.0, np.pi, MANO_JOINT_COUNT)) * 0.002
        vertices = np.tile(joints[:, :1], (1, MANO_VERTEX_COUNT, 1))
        faces = np.tile(
            np.array([[0, 1, 2]], dtype=np.int64), (MANO_FACE_COUNT, 1)
        )
        mesh = ManoMeshSequence("left", vertices, joints, faces)
        angle = np.deg2rad(12.0)
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        official = np.zeros((1, MANO_JOINT_COUNT, 4), dtype=np.float64)
        official[0, :, :3] = joints[0] @ rotation.T
        official[0, :, 3] = 1.0
        index = BimanualFrameIndex((FrameParameterIndex(0, 0, None),))

        _, audit = rigidly_align_mano_to_official_keypoints(
            "left", mesh, index, official
        )

        self.assertEqual(audit.kabsch_frame_count, 0)
        self.assertLessEqual(audit.maximum_rotation_degrees, 10.0)

    def test_rigid_alignment_rejects_insufficient_valid_joints(self):
        model = FakeManoModel()
        mesh = reconstruct_mano_mesh_sequence("right", parameters(1), model)
        official = np.zeros((1, MANO_JOINT_COUNT, 4), dtype=np.float64)
        official[0, :2, 3] = 1.0
        index = BimanualFrameIndex((FrameParameterIndex(0, None, 0),))
        with self.assertRaisesRegex(ValueError, "at least three"):
            rigidly_align_mano_to_official_keypoints(
                "right", mesh, index, official
            )


if __name__ == "__main__":
    unittest.main()
