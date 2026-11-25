import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from src.pipeline import config
from src.pipeline.generate import (
    discover_droid_candidates,
    local_planar_points,
    transform_droid_input_frame,
)


def object_spec(name: str) -> config.S3ObjectSpec:
    return config.S3ObjectSpec(
        bucket="test",
        key=name,
        version_id="version",
        sha256="0" * 64,
        bytes=1,
        etag="etag",
        checksum_crc64nvme="checksum",
    )


def source(frame_count: int = 119) -> config.DroidSourceSpec:
    return config.DroidSourceSpec(
        source_id="droid_test_00001",
        lab="AUTOLab",
        manifest_index=1,
        episode="robotics/droid_raw/1.0.1/AUTOLab/success/example/",
        camera_serial="12345678",
        video_frame_count=frame_count,
        video_width=1280,
        video_height=720,
        h5=object_spec("trajectory.h5"),
        video=object_spec("12345678.mp4"),
    )


def write_h5(path: Path, x_end: float, camera_type: int = 0) -> None:
    rows = 120
    poses = np.zeros((rows, 6), dtype=np.float64)
    poses[:, 0] = np.linspace(0.0, x_end, rows)
    timestamps = np.arange(rows, dtype=np.int64) * 67 + 1_700_000_000_000
    with h5py.File(path, "w") as archive:
        camera_types = archive.create_group("observation/camera_type")
        camera_types.create_dataset(
            "12345678",
            data=np.full(rows, camera_type, dtype=np.int64),
        )
        extrinsics = archive.create_group("observation/camera_extrinsics")
        extrinsics.create_dataset("12345678_left", data=poses)
        cameras = archive.create_group("observation/timestamp/cameras")
        cameras.create_dataset("12345678_estimated_capture", data=timestamps)


class DroidAdapterTest(unittest.TestCase):
    def test_selects_one_metric_fixed_scale_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.h5"
            write_h5(path, x_end=0.4)
            candidates, audit = discover_droid_candidates(path, source())
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].source_kind, "droid-wrist-camera")
        self.assertEqual(candidates[0].offset, 0)
        self.assertGreater(candidates[0].planar_path_m, 0.29)
        np.testing.assert_allclose(
            local_planar_points(candidates[0])[-1],
            np.array([0.2957983193, 0.0]),
            atol=1e-9,
        )
        selected_rows = [
            int(point.rgb.path.rsplit("/", 1)[1])
            for point in candidates[0].points
        ]
        self.assertEqual(selected_rows[:5], [0, 1, 3, 4, 6])
        self.assertEqual(selected_rows[-1], 88)
        self.assertAlmostEqual(candidates[0].end_timestamp, 5.9)
        self.assertEqual(audit["candidate_count"], 1)
        self.assertEqual(audit["video_frames"], 119)
        self.assertEqual(audit["resampled_grid_points"], 80)
        self.assertLessEqual(audit["max_grid_to_source_delta_ms"], 34.0)

    def test_rejects_fixed_scale_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.h5"
            write_h5(path, x_end=3.0)
            candidates, audit = discover_droid_candidates(path, source(120))
        self.assertEqual(candidates, [])
        self.assertEqual(audit["rejected_windows"]["fixed_scale_overflow"], 1)

    def test_requires_frozen_hand_camera_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trajectory.h5"
            write_h5(path, x_end=0.4, camera_type=1)
            with self.assertRaisesRegex(ValueError, "hand-camera serial"):
                discover_droid_candidates(path, source())

    def test_resizes_complete_sixteen_by_nine_frame_without_crop(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:8, :, :] = (255, 0, 0)
        frame[-8:, :, :] = (0, 255, 0)
        transformed = transform_droid_input_frame(frame)
        self.assertEqual(transformed.shape, (480, 640, 3))
        np.testing.assert_array_equal(
            transformed[: config.DROID_INPUT_LETTERBOX_TOP_PX],
            np.full(
                (config.DROID_INPUT_LETTERBOX_TOP_PX, 640, 3),
                config.CANVAS_RGB,
                dtype=np.uint8,
            ),
        )
        self.assertGreater(transformed[config.DROID_INPUT_LETTERBOX_TOP_PX, :, 0].mean(), 200)
        self.assertGreater(
            transformed[config.DROID_INPUT_LETTERBOX_TOP_PX + 359, :, 1].mean(),
            200,
        )

    def test_preserves_complete_nonstandard_source_geometry(self) -> None:
        frame = np.zeros((376, 672, 3), dtype=np.uint8)
        frame[:, :8, :] = (255, 0, 0)
        frame[:, -8:, :] = (0, 255, 0)
        transformed = transform_droid_input_frame(frame)
        self.assertEqual(transformed.shape, (480, 640, 3))
        self.assertGreater(transformed[:, 0, 0].max(), 200)
        self.assertGreater(transformed[:, -1, 1].max(), 200)


if __name__ == "__main__":
    unittest.main()
