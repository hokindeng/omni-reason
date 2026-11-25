"""Synthetic boundary tests for object-pose conversion and interpolation."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.object_pose import (  # noqa: E402
    interpolate_object_transforms,
    load_object_pose_track,
    transform_object_vertices,
)


def write_track(path, values):
    path.write_text(json.dumps(values))
    return load_object_pose_track(path)


class ObjectPoseTest(unittest.TestCase):
    def test_normalizes_pytorch3d_quaternion_and_transposes_rotation(self):
        root_half = np.sqrt(0.5) * 2.0
        with tempfile.TemporaryDirectory() as directory:
            track = write_track(
                Path(directory) / "pose.json",
                {
                    "000000": {
                        "mesh_translation": [[1.0, 2.0, 3.0]],
                        "mesh_rotation": [[root_half, 0.0, 0.0, root_half]],
                    }
                },
            )
        expected = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(track.rotations[0], expected, atol=1e-8)
        np.testing.assert_array_equal(track.translations[0], [1.0, 2.0, 3.0])

    def test_interpolates_translation_and_rotation_without_extrapolation(self):
        with tempfile.TemporaryDirectory() as directory:
            track = write_track(
                Path(directory) / "pose.json",
                {
                    "000000": {
                        "mesh_translation": [0.0, 0.0, 0.0],
                        "mesh_rotation": [1.0, 0.0, 0.0, 0.0],
                    },
                    "000002": {
                        "mesh_translation": [2.0, 0.0, 0.0],
                        "mesh_rotation": [0.0, 0.0, 0.0, 1.0],
                    },
                },
            )
        result = interpolate_object_transforms(track, [0, 1, 2])
        np.testing.assert_allclose(result.translations[:, 0], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(result.rotations[1] @ result.rotations[1].T, np.eye(3))
        with self.assertRaisesRegex(ValueError, "exceed tracked range"):
            interpolate_object_transforms(track, [0, 3])

    def test_applies_rigid_transform(self):
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        transformed = transform_object_vertices([[1.0, 0.0, 0.0]], rotation, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(transformed, [[1.0, 3.0, 3.0]])


if __name__ == "__main__":
    unittest.main()
