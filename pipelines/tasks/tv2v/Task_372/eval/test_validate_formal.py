from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "task372_validate_formal",
    ROOT / "scripts" / "validate_formal.py",
)
assert SPEC is not None and SPEC.loader is not None
VALIDATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATE)

from src.pipeline.render import depth_to_turbo  # noqa: E402


class Task372FormalValidationTests(unittest.TestCase):
    def test_reference_renderer_is_independent_and_equivalent(self) -> None:
        depth = np.full((640, 640), 8.0, dtype=np.float32)
        depth[0, 0] = np.nan
        depth[0, 1] = 0.0
        depth[0, 2] = 0.125
        depth[0, 3] = 800.0
        np.testing.assert_array_equal(
            VALIDATE.reference_depth_to_turbo(depth),
            depth_to_turbo(depth),
        )

    def test_frame_metrics_detect_large_semantic_drift(self) -> None:
        expected = np.zeros((8, 8, 3), dtype=np.uint8)
        observed = np.full((8, 8, 3), 255, dtype=np.uint8)
        metrics = VALIDATE.frame_metrics(observed, expected)
        self.assertEqual(metrics["mae"], 255.0)
        self.assertEqual(metrics["psnr_db"], 0.0)

    def test_codec_tolerances_are_frozen_per_role(self) -> None:
        self.assertEqual(
            VALIDATE.ROLE_TOLERANCES,
            {
                "input": {
                    "maximum_frame_mae": 5.0,
                    "minimum_frame_psnr_db": 28.0,
                },
                "target": {
                    "maximum_frame_mae": 8.5,
                    "minimum_frame_psnr_db": 21.5,
                },
            },
        )

    def test_candidate_indices_are_strict(self) -> None:
        self.assertEqual(VALIDATE.parse_indices("0,3,9"), [0, 3, 9])
        with self.assertRaisesRegex(ValueError, "unique and strictly increasing"):
            VALIDATE.parse_indices("3,3")


if __name__ == "__main__":
    unittest.main()
