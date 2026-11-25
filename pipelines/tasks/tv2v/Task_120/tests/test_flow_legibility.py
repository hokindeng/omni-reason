from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.pipeline.flow import render_flow_hsv


class FlowLegibilityTest(unittest.TestCase):
    def test_square_root_mapping_reduces_background_saturation(self) -> None:
        flow = np.zeros((2, 8, 2), dtype=np.float32)
        flow[:, 2:4, 0] = 1.0
        flow[:, 4:6, 0] = 40.0
        flow[:, 6:8, 0] = 80.0
        invalid = np.zeros((2, 8), dtype=bool)
        invalid[:, 6:8] = True

        rgb = render_flow_hsv(flow, invalid, 40.0)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        self.assertEqual(rgb[0, 0].tolist(), [255, 255, 255])
        self.assertGreaterEqual(int(hsv[0, 2, 1]), 39)
        self.assertLessEqual(int(hsv[0, 2, 1]), 41)
        self.assertGreaterEqual(int(hsv[0, 4, 1]), 254)
        self.assertEqual(rgb[0, 6].tolist(), [0, 0, 0])

    def test_two_pixel_pooling_preserves_adjacent_direction_detail(self) -> None:
        flow = np.zeros((2, 4, 2), dtype=np.float32)
        flow[:, :2, 0] = -5.0
        flow[:, 2:, 0] = 5.0
        rgb = render_flow_hsv(flow, np.zeros((2, 4), dtype=bool), 40.0)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        self.assertEqual(hsv[0, [0, 2], 0].tolist(), [0, 90])

    def test_direction_hues_are_unchanged(self) -> None:
        flow = np.zeros((2, 8, 2), dtype=np.float32)
        flow[:, 0:2] = [-5.0, 0.0]
        flow[:, 2:4] = [5.0, 0.0]
        flow[:, 4:6] = [0.0, 5.0]
        flow[:, 6:8] = [0.0, -5.0]
        rgb = render_flow_hsv(flow, np.zeros((2, 8), dtype=bool), 40.0)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        self.assertEqual(hsv[0, ::2, 0].tolist(), [0, 90, 135, 45])

    def test_mixed_block_averages_only_valid_vectors(self) -> None:
        flow = np.zeros((2, 2, 2), dtype=np.float32)
        flow[..., 0] = 8.0
        flow[0, 0, 0] = -1000.0
        invalid = np.zeros((2, 2), dtype=bool)
        invalid[0, 0] = True
        rgb = render_flow_hsv(flow, invalid, 40.0)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

        self.assertEqual(rgb[0, 0].tolist(), [0, 0, 0])
        self.assertEqual(hsv[1, 1, 0], 90)


if __name__ == "__main__":
    unittest.main()
