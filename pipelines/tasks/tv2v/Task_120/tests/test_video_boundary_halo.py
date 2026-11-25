from __future__ import annotations

import unittest
from pathlib import Path
import sys

import cv2
import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (
    INPUT_VIDEO_CRF,
    INPUT_VIDEO_PIXEL_FORMAT,
    TARGET_VIDEO_CRF,
    TARGET_VIDEO_PIXEL_FORMAT,
)
from src.pipeline.video import VALID_SIDE_INVALID_HALO_PX, write_video


class VideoBoundaryHaloTest(unittest.TestCase):
    def test_fixed_valid_side_halo_excludes_only_nearby_valid_pixels(self) -> None:
        invalid = np.zeros((64, 64), dtype=bool)
        invalid[:, :16] = True
        distance = cv2.distanceTransform((~invalid).astype(np.uint8), cv2.DIST_L2, 3)
        halo = (~invalid) & (distance <= VALID_SIDE_INVALID_HALO_PX)

        self.assertFalse(halo[:, :16].any())
        self.assertTrue(halo[:, 16:24].all())
        self.assertFalse(halo[:, 25:].any())

    def test_no_invalid_pixels_produces_no_halo(self) -> None:
        invalid = np.zeros((64, 64), dtype=bool)
        distance = cv2.distanceTransform((~invalid).astype(np.uint8), cv2.DIST_L2, 3)
        halo = (~invalid) & (distance <= VALID_SIDE_INVALID_HALO_PX)
        self.assertFalse(halo.any())

    def test_codec_quality_roles_are_explicit(self) -> None:
        self.assertEqual(INPUT_VIDEO_CRF, 18)
        self.assertEqual(INPUT_VIDEO_PIXEL_FORMAT, "yuv420p")
        self.assertEqual(TARGET_VIDEO_CRF, 0)
        self.assertEqual(TARGET_VIDEO_PIXEL_FORMAT, "yuv444p")

    def test_write_video_rejects_invalid_crf(self) -> None:
        with self.assertRaisesRegex(ValueError, "CRF"):
            write_video([], Path("/tmp/unused.mp4"), 30.0, crf=-1)

    def test_write_video_rejects_unknown_pixel_format(self) -> None:
        with self.assertRaisesRegex(ValueError, "pixel format"):
            write_video([], Path("/tmp/unused.mp4"), 30.0, pixel_format="rgb24")


if __name__ == "__main__":
    unittest.main()
