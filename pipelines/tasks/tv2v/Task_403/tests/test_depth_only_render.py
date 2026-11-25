"""Focused checks for the Task 403 depth-only rendering contract."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    HEIGHT,
    INVALID_COLOR_RGB,
    PALETTE_COLORS_RGB,
    PALETTE_STOPS_M,
    TARGET_LAYOUT,
    TARGET_OVERLAYS,
    WIDTH,
    render_contract,
)
from src.pipeline.render import render_depth_frame  # noqa: E402


class DepthOnlyRenderTests(unittest.TestCase):
    def test_native_geometry_exact_palette_and_no_overlay(self) -> None:
        depth = np.full((HEIGHT, WIDTH), PALETTE_STOPS_M[4], dtype=np.float32)
        depth[0, : len(PALETTE_STOPS_M)] = PALETTE_STOPS_M
        depth[1, 0] = np.nan
        depth[1, 1] = 0.0

        frame_bgr, valid = render_depth_frame(depth)

        self.assertEqual(frame_bgr.shape, (HEIGHT, WIDTH, 3))
        self.assertEqual(frame_bgr.dtype, np.uint8)
        self.assertTrue(frame_bgr.flags.c_contiguous)
        expected_bgr = np.asarray(PALETTE_COLORS_RGB, dtype=np.uint8)[:, ::-1]
        np.testing.assert_array_equal(
            frame_bgr[0, : len(PALETTE_STOPS_M)], expected_bgr
        )
        np.testing.assert_array_equal(frame_bgr[1, 0], INVALID_COLOR_RGB)
        np.testing.assert_array_equal(frame_bgr[1, 1], INVALID_COLOR_RGB)
        self.assertFalse(valid[1, 0])
        self.assertFalse(valid[1, 1])
        self.assertTrue(valid[2:, :].all())

        # A uniform official depth remains uniform across the full frame; this
        # fails if any title, legend, border, resize canvas, or camera panel is
        # introduced.
        uniform_depth = np.full(
            (HEIGHT, WIDTH), PALETTE_STOPS_M[4], dtype=np.float32
        )
        uniform_frame, uniform_valid = render_depth_frame(uniform_depth)
        expected_uniform = np.asarray(PALETTE_COLORS_RGB[4], dtype=np.uint8)[::-1]
        self.assertTrue(np.all(uniform_frame == expected_uniform))
        self.assertTrue(uniform_valid.all())

    def test_contract_declares_depth_only_target(self) -> None:
        contract = render_contract()
        self.assertEqual(TARGET_LAYOUT, "full-frame-depth-only")
        self.assertEqual(TARGET_OVERLAYS, "none")
        self.assertEqual(contract["target_layout"], TARGET_LAYOUT)
        self.assertEqual(contract["target_overlays"], TARGET_OVERLAYS)


if __name__ == "__main__":
    unittest.main()
