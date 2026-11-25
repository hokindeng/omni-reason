"""Deterministic Task 316 CPU rasterizer tests."""

import sys
import unittest
from pathlib import Path

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.camera import CameraCalibration  # noqa: E402
from src.pipeline.rasterizer import (  # noqa: E402
    composite_categorical_overlay,
    rasterize_distorted_mesh_layers,
)


def calibration(*, distortion=None):
    return CameraCalibration(
        name="test",
        width=80,
        height=60,
        intrinsic=np.array([[50.0, 0.0, 40.0], [0.0, 50.0, 30.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(4) if distortion is None else np.asarray(distortion),
        rotation=np.eye(3),
        translation=np.zeros(3),
    )


TRIANGLE = np.array([[-0.4, -0.4, 1.0], [0.4, -0.4, 1.0], [0.0, 0.4, 1.0]])
FACE = np.array([[0, 1, 2]])


class CpuRasterizerTest(unittest.TestCase):
    def test_nearer_triangle_wins_regardless_of_input_order(self):
        far = TRIANGLE.copy()
        far[:, 2] = 2.0
        near = TRIANGLE.copy()
        for geometries in (
            [(far, FACE, [1]), (near, FACE, [2])],
            [(near, FACE, [2]), (far, FACE, [1])],
        ):
            codes, depth = rasterize_distorted_mesh_layers(geometries, calibration())
            self.assertEqual(codes[30, 40], 2)
            self.assertAlmostEqual(depth[30, 40], 1.0)

    def test_distortion_moves_surface_in_original_pixel_domain(self):
        triangle = np.array([[0.45, -0.03, 1.0], [0.55, -0.03, 1.0], [0.5, 0.07, 1.0]])
        undistorted, _ = rasterize_distorted_mesh_layers(
            [(triangle, FACE, [3])], calibration()
        )
        distorted, _ = rasterize_distorted_mesh_layers(
            [(triangle, FACE, [3])], calibration(distortion=[0.4, 0.0, 0.0, 0.0])
        )
        undistorted_x = np.argwhere(undistorted == 3)[:, 1].mean()
        distorted_x = np.argwhere(distorted == 3)[:, 1].mean()
        self.assertGreater(distorted_x, undistorted_x)

    def test_composite_preserves_every_pixel_outside_support(self):
        codes, _ = rasterize_distorted_mesh_layers(
            [(TRIANGLE, FACE, [7])], calibration()
        )
        frame = (
            np.arange(80 * 60 * 3, dtype=np.uint32).reshape(60, 80, 3).astype(np.uint8)
        )
        palette = np.zeros((256, 3), dtype=np.uint8)
        palette[7] = [10, 20, 30]
        alphas = np.zeros(256, dtype=np.uint8)
        alphas[7] = 128
        target, support = composite_categorical_overlay(frame, codes, palette, alphas)
        np.testing.assert_array_equal(target[~support], frame[~support])
        self.assertTrue(np.any(target[support] != frame[support]))

    def test_rejects_invalid_face_code(self):
        with self.assertRaisesRegex(ValueError, "face codes"):
            rasterize_distorted_mesh_layers([(TRIANGLE, FACE, [0])], calibration())


if __name__ == "__main__":
    unittest.main()
