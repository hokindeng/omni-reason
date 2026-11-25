from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parents[1] / "src" / "pipeline" / "visuals.py"
SPEC = importlib.util.spec_from_file_location("task331_visuals", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class VisualSemanticsTest(unittest.TestCase):
    def test_palette_is_fixed_by_semantic_role(self) -> None:
        self.assertEqual(MODULE.ROLE_COLORS_HEX["neutral"], "#F2F2F2")
        self.assertEqual(MODULE.ROLE_COLORS_HEX["tool"], "#E69F00")
        self.assertEqual(MODULE.ROLE_COLORS_HEX["target"], "#56B4E9")
        self.assertEqual(len(set(MODULE.ROLE_COLORS_HEX.values())), 4)

    def test_camera_is_fixed_from_full_union(self) -> None:
        points = np.array(
            [
                [-0.2, -0.1, 0.4],
                [0.3, 0.2, 0.7],
                [-0.1, 0.3, 0.6],
                [0.1, -0.2, 0.5],
            ]
        )
        camera = MODULE.fixed_camera(points)
        np.testing.assert_allclose(camera["lookat"], [0.05, 0.05, 0.55])
        self.assertGreaterEqual(camera["distance_m"], MODULE.CAMERA_MIN_DISTANCE_M)
        self.assertEqual(MODULE.CAMERA_DISTANCE_FACTOR, 1.40)

    def test_semantic_pixel_classifier_separates_roles(self) -> None:
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        frame[:10, :, :] = (230, 159, 0)
        frame[10:, :, :] = (86, 180, 233)
        counts = MODULE.semantic_pixel_counts(frame)
        self.assertEqual(counts, {"tool": 200, "target": 200})

    def test_visibility_summary_uses_frozen_threshold(self) -> None:
        summary = MODULE.visibility_summary([499, 500, 750, 1000, 500])
        self.assertEqual(summary["visible_frame_count"], 4)
        self.assertAlmostEqual(summary["visible_frame_fraction"], 0.8)


if __name__ == "__main__":
    unittest.main()
