from __future__ import annotations

import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.geometry import BEV_SIZE, lane_centerline, render_map_reference  # noqa: E402
from src.pipeline.mosaic import CAMERAS, MOSAIC_HEIGHT, MOSAIC_WIDTH, render_mosaic  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    EXPECTED_CANDIDATES,
    FUTURE_FRAMES,
    PAST_FRAMES,
    PROMPT,
    TASK_ID,
    TASK_NAME,
)

SCRIPTS_ROOT = PIPELINE_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_ROOT))
from materialize_archive import record_coverage, selected_member  # noqa: E402


class Task631ContractTests(unittest.TestCase):
    def test_task_identity_and_temporal_contract(self) -> None:
        self.assertEqual(TASK_ID, "Task_631")
        self.assertEqual(
            TASK_NAME,
            "av2_multiview_rgb_and_map_to_future_3d_scene_evolution",
        )
        self.assertEqual((PAST_FRAMES, FUTURE_FRAMES), (50, 20))
        self.assertEqual(EXPECTED_CANDIDATES, 1697)
        self.assertIn("Reference", PROMPT)
        self.assertIn("contains none", PROMPT)

    def test_mosaic_is_seven_view_1080p(self) -> None:
        self.assertEqual(len(CAMERAS), 7)
        self.assertEqual((MOSAIC_WIDTH, MOSAIC_HEIGHT), (1920, 1080))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = {}
            for index, camera in enumerate(CAMERAS):
                path = root / f"{camera}.jpg"
                source = np.full((155, 205, 3), (index * 20, 80, 160), dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(path), source))
                images[camera] = path
            mosaic = render_mosaic(images)
        self.assertEqual(mosaic.shape, (1080, 1920, 3))
        self.assertGreater(float(mosaic.mean()), 0)

    def test_lane_centerline_and_static_reference(self) -> None:
        lane = {
            "left_lane_boundary": [{"x": 0, "y": 2, "z": 0}, {"x": 20, "y": 2, "z": 0}],
            "right_lane_boundary": [{"x": 0, "y": -2, "z": 0}, {"x": 20, "y": -2, "z": 0}],
            "is_intersection": False,
        }
        np.testing.assert_allclose(lane_centerline(lane)[:, :2], [[0, 0], [20, 0]])
        pose = {
            "qw": 1.0,
            "qx": 0.0,
            "qy": 0.0,
            "qz": 0.0,
            "tx_m": 0.0,
            "ty_m": 0.0,
            "tz_m": 0.0,
        }
        static_map = {
            "drivable_areas": {},
            "pedestrian_crossings": {},
            "lane_segments": {"lane": lane},
        }
        reference = render_map_reference(static_map, pose)
        self.assertEqual(reference.shape, (BEV_SIZE, BEV_SIZE, 3))
        self.assertGreater(int(reference.max()), 0)

    def test_materialized_camera_coverage_uses_camera_directory(self) -> None:
        seen_aux = {}
        seen_cameras = {}
        record_coverage(
            ("train", "log-id", "sensors", "cameras", "ring_front_center", "1.jpg"),
            seen_aux,
            seen_cameras,
        )
        self.assertEqual(seen_aux, {})
        self.assertEqual(seen_cameras, {"log-id": {"ring_front_center"}})

    def test_materializer_excludes_stereo_cameras(self) -> None:
        ring = tarfile.TarInfo(
            "sensor/train/log-id/sensors/cameras/ring_front_center/1.jpg"
        )
        stereo = tarfile.TarInfo(
            "sensor/train/log-id/sensors/cameras/stereo_front_left/1.jpg"
        )
        self.assertIsNotNone(selected_member(ring, {"log-id"}))
        self.assertIsNone(selected_member(stereo, {"log-id"}))


if __name__ == "__main__":
    unittest.main()
