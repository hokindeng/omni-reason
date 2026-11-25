"""Synthetic tests for GigaHands calibration and distorted projection."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.camera import (  # noqa: E402
    CameraCalibration,
    gigahands_qvec_to_rotation,
    project_distorted_points,
    read_gigahands_calibrations,
    summarize_reprojection,
)


def calibration(*, distortion=None):
    return CameraCalibration(
        name="brics-odroid-001_cam0",
        width=1280,
        height=720,
        intrinsic=np.array([[100.0, 0.0, 10.0], [0.0, 200.0, 20.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(4) if distortion is None else np.asarray(distortion),
        rotation=np.eye(3),
        translation=np.zeros(3),
    )


class GigaHandsCameraTest(unittest.TestCase):
    def test_parses_official_row_order_and_identity_rotation(self):
        row = "1 1280 720 100 200 10 20 0.1 0.2 0.01 0.02 cam_a 1 0 0 0 1 2 3\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "optim_params.txt"
            path.write_text(row)
            result = read_gigahands_calibrations(path)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].name, "cam_a")
        self.assertEqual((result[0].width, result[0].height), (1280, 720))
        np.testing.assert_array_equal(result[0].rotation, np.eye(3))
        np.testing.assert_array_equal(result[0].translation, [1.0, 2.0, 3.0])
        self.assertFalse(result[0].intrinsic.flags.writeable)

    def test_rejects_non_unit_quaternion(self):
        with self.assertRaisesRegex(ValueError, "unit norm"):
            gigahands_qvec_to_rotation([2.0, 0.0, 0.0, 0.0])

    def test_projects_in_original_distorted_pixel_space(self):
        points = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0]])
        projected, depth, valid = project_distorted_points(
            points,
            calibration(distortion=[0.1, 0.0, 0.0, 0.0]),
        )

        np.testing.assert_allclose(projected[0], [10.0, 20.0])
        # x=0.5, radial scale=1 + 0.1*(0.5**2)=1.025.
        np.testing.assert_allclose(projected[1], [61.25, 20.0])
        np.testing.assert_array_equal(depth, [1.0, 1.0])
        np.testing.assert_array_equal(valid, [True, True])

    def test_excludes_behind_camera_points_and_summarizes_error(self):
        projected, _, valid = project_distorted_points(
            [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], calibration()
        )
        self.assertTrue(np.isnan(projected[1]).all())
        summary = summarize_reprojection(
            projected,
            [[13.0, 24.0, 1.0], [0.0, 0.0, 1.0]],
            valid,
        )
        self.assertEqual(summary.median_error_px, 5.0)
        self.assertEqual(summary.p95_error_px, 5.0)
        self.assertEqual(summary.point_count, 1)


if __name__ == "__main__":
    unittest.main()
