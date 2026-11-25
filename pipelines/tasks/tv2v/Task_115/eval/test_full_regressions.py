#!/usr/bin/env python3
"""Raw-backed regression coverage for the four failures found by the first Full scan."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TaskPipeline, VSPWSource  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    MAX_TARGET_INTERIOR_CHANNEL_ERROR,
    MIN_INPUT_RGB_PSNR_DB,
)


RAW_ROOT = os.environ.get("TASK115_RAW_ROOT")


@unittest.skipUnless(RAW_ROOT, "set TASK115_RAW_ROOT to the extracted VSPW Raw root")
class FullRegressionTest(unittest.TestCase):
    def test_exact_full_failures_pass_without_encoding_changes(self) -> None:
        assert RAW_ROOT is not None
        source = VSPWSource(Path(RAW_ROOT))
        candidates, _ = source.inventory()
        expected_sources = {
            367: "1251_KYlq98PUhSo",
            1464: "457_ZjZmh_UnabA",
            2255: "353_-5sqmCF8OFU",
            2349: "82_xz40b41FHfs",
        }
        self.assertEqual(len(candidates), 2495)
        for index, source_id in expected_sources.items():
            self.assertEqual(candidates[index].sequence_id, source_id)

        fallback = candidates[2255]
        self.assertEqual(fallback.window_start, 30)
        self.assertEqual(fallback.frames[0].stem, "00000408")
        self.assertEqual(fallback.frames[-1].stem, "00000452")

        with tempfile.TemporaryDirectory(prefix="task115-regression-") as temporary:
            pipeline = TaskPipeline(
                PipelineConfig(
                    raw_root=Path(RAW_ROOT),
                    output_root=Path(temporary),
                    repository_root=REPOSITORY_ROOT,
                ),
                source,
            )
            results = pipeline.generate(tuple(candidates[index] for index in expected_sources))

        audits = {result["sample_id"]: result["media_audit"] for result in results}
        psnr = audits[candidates[367].sample_id]["input_rgb_psnr_db"]
        self.assertGreaterEqual(psnr, MIN_INPUT_RGB_PSNR_DB)
        self.assertLess(psnr, 30.0)
        self.assertEqual(
            audits[candidates[1464].sample_id]["target_interior_max_channel_error"],
            14,
        )
        self.assertEqual(
            audits[candidates[2349].sample_id]["target_interior_max_channel_error"],
            13,
        )
        for audit in audits.values():
            self.assertGreaterEqual(audit["input_rgb_psnr_db"], MIN_INPUT_RGB_PSNR_DB)
            self.assertLessEqual(
                audit["target_interior_max_channel_error"],
                MAX_TARGET_INTERIOR_CHANNEL_ERROR,
            )


if __name__ == "__main__":
    unittest.main()
