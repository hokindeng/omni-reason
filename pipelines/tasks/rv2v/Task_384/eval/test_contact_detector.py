from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import _detect_contact_from_residuals  # noqa: E402


class ContactDetectorTest(unittest.TestCase):
    def test_centered_release_ignores_persistent_raw_color_drift(self) -> None:
        raw = np.array([0.003] * 40 + [0.020] * 20 + [0.012] * 10, dtype=np.float32)
        centered = np.array(
            [0.003] * 40 + [0.020] * 20 + [0.004] * 10, dtype=np.float32
        )
        result = _detect_contact_from_residuals(raw, centered)
        self.assertEqual(result["stable_contact_onset_frame"], 40)
        self.assertEqual(result["stable_contact_release_frame"], 60)
        self.assertAlmostEqual(result["centered_release_threshold"], 0.0047, places=6)

    def test_ten_frames_are_required_for_stable_onset(self) -> None:
        raw = np.array(
            [0.003] * 40 + [0.020] * 9 + [0.003] * 10, dtype=np.float32
        )
        centered = raw.copy()
        with self.assertRaisesRegex(ValueError, "no stable contact onset"):
            _detect_contact_from_residuals(raw, centered)

    def test_release_response_threshold_backdates_confirmed_separation(self) -> None:
        raw = np.array(
            [0.003] * 20
            + [0.007] * 30
            + [0.024] * 20
            + [0.0092]
            + [0.0086] * 5
            + [0.0076] * 5,
            dtype=np.float32,
        )
        centered = raw.copy()
        result = _detect_contact_from_residuals(raw, centered)
        self.assertEqual(result["stable_contact_onset_frame"], 50)
        self.assertEqual(result["stable_contact_release_frame"], 71)
        self.assertAlmostEqual(result["centered_release_threshold"], 0.0087, places=6)

    def test_five_frames_are_required_for_release(self) -> None:
        raw = np.array(
            [0.003] * 30
            + [0.020] * 10
            + [0.020] * 10
            + [0.012] * 4
            + [0.020] * 5
            + [0.012] * 5,
            dtype=np.float32,
        )
        centered = np.array(
            [0.003] * 30
            + [0.020] * 20
            + [0.004] * 4
            + [0.020] * 5
            + [0.004] * 5,
            dtype=np.float32,
        )
        result = _detect_contact_from_residuals(raw, centered)
        self.assertEqual(result["stable_contact_release_frame"], 59)

    def test_centered_response_must_exceed_baseline(self) -> None:
        raw = np.array(
            [0.003] * 40 + [0.020] * 10, dtype=np.float32
        )
        centered = np.array([0.003] * 50, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "does not exceed"):
            _detect_contact_from_residuals(raw, centered)


if __name__ == "__main__":
    unittest.main()
