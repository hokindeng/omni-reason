"""Tests for full-sequence Task 316 keypoint alignment evidence."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


from src.pipeline.alignment import (  # noqa: E402
    choose_quantile_frames,
    match_projected_hands,
    read_keypoint_jsonl,
    summarize_sequence_reprojection,
)
from src.pipeline.camera import CameraCalibration  # noqa: E402


TASK_ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = TASK_ROOT / "scripts" / "audit_full_alignment_privacy.py"
AUDIT_SPEC = importlib.util.spec_from_file_location("audit_full_alignment_privacy", AUDIT_PATH)
AUDIT = importlib.util.module_from_spec(AUDIT_SPEC)
AUDIT_SPEC.loader.exec_module(AUDIT)


def calibration():
    return CameraCalibration(
        name="camera",
        width=100,
        height=80,
        intrinsic=np.array([[50.0, 0.0, 50.0], [0.0, 50.0, 40.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(4),
        rotation=np.eye(3),
        translation=np.zeros(3),
    )


class AlignmentEvidenceTest(unittest.TestCase):
    def test_reads_flat_and_nested_keypoint_jsonl(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            flat = root / "flat.jsonl"
            nested = root / "nested.jsonl"
            flat.write_text(str([1.0, 2.0, 1.0] * 21).replace("'", '"') + "\n")
            nested.write_text(str([[1.0, 2.0, 3.0, 1.0]] * 21).replace("'", '"') + "\n")
            self.assertEqual(read_keypoint_jsonl(flat, coordinate_count=2).shape, (1, 21, 3))
            self.assertEqual(read_keypoint_jsonl(nested, coordinate_count=3).shape, (1, 21, 4))

    def test_summarizes_exact_projection_and_confidence_filtering(self):
        points = np.zeros((2, 21, 4), dtype=np.float64)
        points[:, :, :3] = [0.0, 0.0, 1.0]
        points[:, :, 3] = 1.0
        observed = np.zeros((2, 21, 3), dtype=np.float64)
        observed[:, :, :2] = [50.0, 40.0]
        observed[:, :, 2] = 1.0
        points[1, :, 3] = 0.0
        audit = summarize_sequence_reprojection(points, observed, calibration())
        self.assertEqual(audit.valid_point_count, 21)
        self.assertEqual(audit.valid_frame_count, 1)
        self.assertEqual(audit.valid_frame_fraction, 0.5)
        self.assertEqual(audit.p95_error_px, 0.0)
        self.assertEqual(audit.observed_in_frame_fraction, 1.0)

    def test_rejects_frame_count_mismatch(self):
        points = np.zeros((2, 21, 4))
        observed = np.zeros((1, 21, 3))
        with self.assertRaisesRegex(ValueError, "same frames"):
            summarize_sequence_reprojection(points, observed, calibration())

    def test_quantile_selection_is_inclusive_and_unique(self):
        valid = np.array([False, True, True, False, True, True, True], dtype=np.bool_)
        self.assertEqual(choose_quantile_frames(valid, 3), (1, 4, 6))

    def test_matches_detection_order_by_geometry_not_handedness(self):
        left = np.column_stack((np.arange(21), np.zeros(21))).astype(np.float64)
        right = left + [100.0, 0.0]
        detections = np.stack((right + 1.0, left + 2.0))
        matches = match_projected_hands(
            {"left": left, "right": right},
            {"left": np.ones(21, dtype=np.bool_), "right": np.ones(21, dtype=np.bool_)},
            detections,
        )
        self.assertEqual(matches["left"].detection_index, 1)
        self.assertEqual(matches["right"].detection_index, 0)
        self.assertAlmostEqual(matches["right"].median_error_px, np.sqrt(2.0))

    def test_projects_dense_hand_prefix_and_masks_to_chosen_frames(self):
        points = np.zeros((4, 21, 4), dtype=np.float64)
        points[:, :, :3] = [0.0, 0.0, 1.0]
        points[:, :, 3] = 1.0
        projected, visible = AUDIT.project_hand_sequence(
            points, [1, 3], 5, calibration()
        )
        self.assertEqual(projected.shape, (5, 21, 2))
        self.assertFalse(visible[0].any())
        self.assertTrue(visible[1].all())
        self.assertFalse(visible[2].any())
        self.assertTrue(visible[3].all())
        self.assertTrue(np.isnan(projected[4]).all())

    def test_rejects_dense_keypoint_prefix_longer_than_rgb(self):
        points = np.zeros((6, 21, 4), dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "RGB-frame prefix"):
            AUDIT.project_hand_sequence(points, [0], 5, calibration())

    def test_rejects_chosen_frame_outside_dense_keypoint_prefix(self):
        points = np.zeros((2, 21, 4), dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "dense 3D keypoint prefix"):
            AUDIT.project_hand_sequence(points, [0, 2], 5, calibration())

    def test_shard_selection_is_complete_disjoint_and_stable(self):
        units = [{"unit_id": str(index)} for index in range(10)]
        shards = [AUDIT.select_shard_units(units, 3, index) for index in range(3)]
        self.assertEqual(
            [[unit["unit_id"] for unit in shard] for shard in shards],
            [["0", "3", "6", "9"], ["1", "4", "7"], ["2", "5", "8"]],
        )
        self.assertEqual(
            sorted(unit["unit_id"] for shard in shards for unit in shard),
            sorted(unit["unit_id"] for unit in units),
        )

    def test_rejects_invalid_shard_coordinates(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            AUDIT.select_shard_units([], 0, 0)
        with self.assertRaisesRegex(ValueError, "inside"):
            AUDIT.select_shard_units([], 2, 2)

    def test_projected_hand_roi_uses_expanded_clipped_search_region(self):
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        projected = np.tile([60.0, 50.0], (21, 1))
        crop, bounds = AUDIT.projected_hand_roi(
            frame, projected, np.ones(21, dtype=np.bool_)
        )
        self.assertEqual(bounds, [0, 0, 120, 100])
        self.assertEqual(crop.shape, frame.shape)

    def test_hand_analysis_resize_deterministically_upsamples_small_roi(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        resized, scale = AUDIT.resize_for_analysis(
            frame, 960, minimum_dimension=512
        )
        self.assertEqual(resized.shape, (256, 512, 3))
        self.assertEqual(scale, 2.56)


if __name__ == "__main__":
    unittest.main()
