"""Boundary tests for exact GigaHands same-view source resolution."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.camera import CameraCalibration  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    bind_explicit_same_view_source,
    resolve_same_view_sources,
)


def calibration(name):
    return CameraCalibration(
        name=name,
        width=1280,
        height=720,
        intrinsic=np.eye(3),
        distortion=np.zeros(4),
        rotation=np.eye(3),
        translation=np.zeros(3),
    )


def write_candidate(root, camera, timestamp, *, left_rows=2, right_rows=2, time_rows=2):
    stem = f"{camera}_{timestamp}"
    video_root = root / "rgb_vid" / camera
    left_root = root / "keypoints_2d" / "left" / "004"
    right_root = root / "keypoints_2d" / "right" / "004"
    for directory in (video_root, left_root, right_root):
        directory.mkdir(parents=True, exist_ok=True)
    (video_root / f"{stem}.mp4").write_bytes(b"video")
    (video_root / f"{stem}.txt").write_text("\n".join(["timestamp"] * time_rows) + "\n")
    (left_root / f"{stem}.jsonl").write_text("\n".join(["[]"] * left_rows) + "\n")
    (right_root / f"{stem}.jsonl").write_text("\n".join(["[]"] * right_rows) + "\n")
    return stem


class SameViewSourceTest(unittest.TestCase):
    def test_orders_exact_candidates_by_authoritative_camera_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera_a = "brics-odroid-001_cam0"
            camera_b = "brics-odroid-002_cam0"
            write_candidate(root, camera_a, "100")
            write_candidate(root, camera_b, "101")
            result = resolve_same_view_sources(
                root,
                sequence_id=4,
                calibrations=[calibration(camera_a), calibration(camera_b)],
                camera_order=[camera_b, camera_a],
            )

        self.assertEqual([item.camera_name for item in result.candidates], [camera_b, camera_a])
        self.assertTrue(all(item.frame_count == 2 for item in result.candidates))
        self.assertEqual(result.exclusions, ())

    def test_excludes_mismatched_counts_without_selecting_a_nearby_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = "brics-odroid-011_cam0"
            stem = write_candidate(root, camera, "100", right_rows=1)
            result = resolve_same_view_sources(
                root,
                sequence_id=4,
                calibrations=[calibration(camera)],
                camera_order=[camera],
            )

        self.assertEqual(result.candidates, ())
        self.assertEqual([(item.stem, item.reason) for item in result.exclusions], [(stem, "frame_count_mismatch")])

    def test_excludes_missing_bilateral_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = "brics-odroid-011_cam0"
            stem = write_candidate(root, camera, "100")
            (root / "keypoints_2d" / "right" / "004" / f"{stem}.jsonl").unlink()
            result = resolve_same_view_sources(
                root,
                sequence_id=4,
                calibrations=[calibration(camera)],
                camera_order=[camera],
            )

        self.assertEqual(result.candidates, ())
        self.assertEqual(result.exclusions[0].reason, "missing_right_keypoints")

    def test_resolves_explicit_separate_rgb_sequence_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = "brics-odroid-001_cam0"
            stem = write_candidate(root, camera, "100")
            external = root / "separate-rgb"
            destination = external / camera
            destination.mkdir(parents=True)
            embedded = root / "rgb_vid" / camera
            (embedded / f"{stem}.mp4").replace(destination / f"{stem}.mp4")
            (embedded / f"{stem}.txt").replace(destination / f"{stem}.txt")
            result = resolve_same_view_sources(
                root,
                sequence_id=4,
                calibrations=[calibration(camera)],
                camera_order=[camera],
                rgb_sequence_root=external,
            )

        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.candidates[0].video_path.parent, destination)

    def test_binds_hashed_full_source_without_unreleased_2d_keypoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = "brics-odroid-001_cam0"
            video = root / camera / f"{camera}_123.mp4"
            timestamp = video.with_suffix(".txt")
            video.parent.mkdir(parents=True)
            video.write_bytes(b"exact-video")
            timestamp.write_text("1\n2\n", encoding="utf-8")
            source = bind_explicit_same_view_source(
                video_path=video,
                timestamp_path=timestamp,
                camera_name=camera,
                calibrations=[calibration(camera)],
                expected_frame_count=2,
                expected_video_sha256=hashlib.sha256(b"exact-video").hexdigest(),
                expected_timestamp_sha256=hashlib.sha256(b"1\n2\n").hexdigest(),
            )

        self.assertIsNone(source.left_keypoints_path)
        self.assertIsNone(source.right_keypoints_path)
        self.assertEqual(source.frame_count, 2)

    def test_explicit_full_source_rejects_frame_count_change(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            camera = "brics-odroid-001_cam0"
            video = root / camera / f"{camera}_123.mp4"
            timestamp = video.with_suffix(".txt")
            video.parent.mkdir(parents=True)
            video.write_bytes(b"video")
            timestamp.write_text("1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frame count"):
                bind_explicit_same_view_source(
                    video_path=video,
                    timestamp_path=timestamp,
                    camera_name=camera,
                    calibrations=[calibration(camera)],
                    expected_frame_count=2,
                    expected_video_sha256=hashlib.sha256(b"video").hexdigest(),
                    expected_timestamp_sha256=hashlib.sha256(b"1\n").hexdigest(),
                )


if __name__ == "__main__":
    unittest.main()
