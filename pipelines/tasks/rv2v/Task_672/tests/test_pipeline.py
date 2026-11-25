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

from src.pipeline.geometry import (  # noqa: E402
    BEV_SIZE,
    CATEGORY_RGB_HEX,
    lane_centerline,
    render_dynamic_frame,
    render_map_reference,
)
from src.pipeline.mosaic import CAMERAS, MOSAIC_HEIGHT, MOSAIC_WIDTH, render_mosaic  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    EXPECTED_CANDIDATES,
    WINDOW_FRAMES,
    PROMPT,
    TASK_ID,
    TASK_NAME,
    synchronized_windows,
)

SCRIPTS_ROOT = PIPELINE_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_ROOT))
from materialize_archive import record_coverage, selected_member  # noqa: E402


class Task672ContractTests(unittest.TestCase):
    def test_task_identity_and_temporal_contract(self) -> None:
        self.assertEqual(TASK_ID, "Task_672")
        self.assertEqual(
            TASK_NAME,
            "av2_multiview_rgb_and_map_to_synchronized_3d_scene_bev",
        )
        self.assertEqual(WINDOW_FRAMES, 50)
        self.assertEqual(EXPECTED_CANDIDATES, 1712)
        self.assertIn("Reference", PROMPT)
        self.assertIn("same five seconds", PROMPT)
        self.assertIn("frame 26 of 50 (time 2.5 s)", PROMPT)
        self.assertIn("center of the Reference", PROMPT)
        self.assertNotIn("pixel", PROMPT)
        for category, color in CATEGORY_RGB_HEX.items():
            self.assertIn(f"{category}={color}", PROMPT)
        self.assertNotIn("AV2", PROMPT)
        self.assertNotIn("Argoverse", PROMPT)

    def test_window_selection_does_not_cross_gap_or_overlap(self) -> None:
        first = [index * 100_000_000 for index in range(110)]
        second = [first[-1] + 200_000_000 + index * 100_000_000 for index in range(50)]
        windows = synchronized_windows(first + second)
        self.assertEqual([len(window) for window in windows], [50, 50, 50])
        self.assertEqual(windows[0], first[:50])
        self.assertEqual(windows[1], first[50:100])
        self.assertEqual(windows[2], second)
        self.assertEqual(len(set(sum(windows, []))), 150)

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
        static_background = render_map_reference(static_map, pose, show_anchor=False)
        self.assertEqual(reference.shape, (BEV_SIZE, BEV_SIZE, 3))
        self.assertGreater(int(reference.max()), 0)
        self.assertEqual(reference[242, 256].tolist(), [245, 245, 245])
        self.assertFalse(np.array_equal(reference[242, 256], static_background[242, 256]))

        trails = {}
        ego_trail = []
        first, _ = render_dynamic_frame(static_background, pose, [], pose, trails, ego_trail)
        second_pose = {**pose, "tx_m": 1.0}
        second, _ = render_dynamic_frame(static_background, second_pose, [], pose, trails, ego_trail)
        self.assertEqual(len(ego_trail), 2)
        self.assertFalse(np.array_equal(first, second))
        self.assertEqual(first[242, 256].tolist(), reference[242, 256].tolist())

        early_pose = {**pose, "tx_m": -10.0}
        early, _ = render_dynamic_frame(static_background, early_pose, [], pose, {}, [])
        np.testing.assert_array_equal(early[242, 256], static_background[242, 256])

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
