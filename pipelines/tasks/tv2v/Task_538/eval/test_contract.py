from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import balanced_segment_ranges, build_candidates, trajectory_split
from src.pipeline.config import DEFAULT_CONFIG, PROMPT
from src.pipeline.render import decode_depth, depth_to_turbo, expected_disparity_px, stereo_frame


class Task538ContractTests(unittest.TestCase):
    def test_frozen_identity_layout_timing_and_metric_geometry(self) -> None:
        DEFAULT_CONFIG.validate()
        self.assertEqual(DEFAULT_CONFIG.input_width, 1280)
        self.assertEqual(DEFAULT_CONFIG.target_width, 640)
        self.assertEqual(DEFAULT_CONFIG.fps, 10.0)
        self.assertEqual(DEFAULT_CONFIG.disparity_numerator_px_m, 80.0)
        self.assertEqual(
            (DEFAULT_CONFIG.target_video_codec, DEFAULT_CONFIG.target_pixel_format, DEFAULT_CONFIG.target_crf),
            ("libx264rgb", "rgb24", 0),
        )
        self.assertIn("stereo calibration and baseline supplied", PROMPT)
        self.assertIn("fixed, monotonic depth-to-color mapping", PROMPT)
        self.assertIn("do not output relative depth", PROMPT)

    def test_stereo_layout_is_exact_left_then_right(self) -> None:
        left = np.full((640, 640, 3), 17, dtype=np.uint8)
        right = np.full((640, 640, 3), 231, dtype=np.uint8)
        joined = stereo_frame(left, right)
        self.assertEqual(joined.shape, (640, 1280, 3))
        np.testing.assert_array_equal(joined[:, :640], left)
        np.testing.assert_array_equal(joined[:, 640:], right)

    def test_packed_float_depth_round_trip_and_fixed_scale(self) -> None:
        depth = np.full((640, 640), 40.0, dtype="<f4")
        depth[0, :5] = [0.0, np.nan, 20.0, 80.0, 160.0]
        packed = depth[..., None].view("u1")
        payload = io.BytesIO()
        Image.fromarray(packed, mode="RGBA").save(payload, format="PNG")
        decoded = decode_depth(payload.getvalue())
        np.testing.assert_array_equal(decoded, depth)
        rendered = depth_to_turbo(decoded)
        endpoints = cv2.applyColorMap(np.array([[0, 255]], dtype=np.uint8), cv2.COLORMAP_TURBO)[0, :, ::-1]
        np.testing.assert_array_equal(rendered[0, 0], [0, 0, 0])
        np.testing.assert_array_equal(rendered[0, 1], [0, 0, 0])
        np.testing.assert_array_equal(rendered[0, 3], endpoints[1])
        np.testing.assert_array_equal(rendered[0, 4], endpoints[1])

    def test_metric_disparity_witness(self) -> None:
        depth = np.array([[80.0, 40.0, 20.0, 10.0, 0.0]], dtype=np.float32)
        disparity = expected_disparity_px(depth)
        np.testing.assert_allclose(disparity[0, :4], [1.0, 2.0, 4.0, 8.0])
        self.assertTrue(np.isnan(disparity[0, 4]))

    def test_balanced_windows_and_trajectory_isolation(self) -> None:
        self.assertEqual(balanced_segment_ranges(49), ())
        self.assertEqual(balanced_segment_ranges(101), ((0, 51), (51, 101)))
        rows = [
            {"source_id": "B/Data_hard/P002", "environment": "B", "difficulty": "hard", "trajectory": "P002", "accepted": True, "first_frame_id": 0, "accepted_contiguous_frame_count": 100},
            {"source_id": "A/Data_easy/P001", "environment": "A", "difficulty": "easy", "trajectory": "P001", "accepted": True, "first_frame_id": 10, "accepted_contiguous_frame_count": 101},
            {"source_id": "A/Data_easy/P003", "environment": "A", "difficulty": "easy", "trajectory": "P003", "accepted": False, "first_frame_id": 0, "accepted_contiguous_frame_count": 100},
        ]
        candidates = build_candidates(rows)
        self.assertEqual([c.ordinal for c in candidates], [0, 1, 2])
        self.assertEqual(candidates[0].source_id, "A/Data_easy/P001")
        self.assertEqual(candidates[0].frame_ids[0], 10)
        self.assertEqual(candidates[1].frame_ids[-1], 110)
        self.assertEqual(candidates[2].source_id, "B/Data_hard/P002")
        self.assertTrue(all(c.split == trajectory_split(c.source_id) for c in candidates))


if __name__ == "__main__":
    unittest.main()
