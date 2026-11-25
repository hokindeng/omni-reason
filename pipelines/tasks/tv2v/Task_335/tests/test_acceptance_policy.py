from __future__ import annotations

import json
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]


class AcceptancePolicyTest(unittest.TestCase):
    def test_all_documented_self_defined_restrictions_are_removed(self) -> None:
        audit = json.loads(
            (TASK_ROOT / "design/2026-08-28_acceptance-policy-audit.json").read_text()
        )
        self.assertEqual(audit["pipeline_version"], "1.3.0")
        self.assertEqual(
            audit["removed_self_defined_workarounds"][0]["name"],
            "lossless_crf_zero_encoding",
        )
        self.assertEqual(
            {record["name"] for record in audit["removed_self_defined_restrictions"]},
            {
                "minimum_input_luma_reduction_u8",
                "minimum_target_saturation_lift",
                "minimum_spatial_edge_correlation",
                "target_highlight_fraction_relationship",
                "maximum_encoded_mae_u8",
                "black_frame_peak_heuristic",
            },
        )

    def test_pipeline_contains_no_former_rejection_implementation(self) -> None:
        config = (TASK_ROOT / "src/pipeline/config.py").read_text()
        sample = (TASK_ROOT / "src/pipeline/sample.py").read_text()
        media = (TASK_ROOT / "src/pipeline/media.py").read_text()
        for forbidden in (
            "MIN_INPUT_LUMA_REDUCTION_U8",
            "MIN_TARGET_SATURATION_LIFT",
            "MIN_SPATIAL_EDGE_CORRELATION",
            "MAX_ENCODED_MAE_U8",
        ):
            self.assertNotIn(forbidden, config + sample + media)
        self.assertNotIn("_appearance_gates", sample)
        self.assertNotIn("_require_appearance", sample)
        self.assertNotIn("appearance contract failed", sample)
        self.assertNotIn("encoded video drift exceeds MAE limit", media)
        self.assertNotIn("encoded video contains a black frame", media)
        self.assertIn("OUTPUT_CRF = 18", config)
        self.assertNotIn("OUTPUT_CRF = 0", config)

    def test_metrics_are_observations_and_human_review_is_required(self) -> None:
        sample = (TASK_ROOT / "src/pipeline/sample.py").read_text()
        self.assertIn('"appearance_metrics": metrics', sample)
        self.assertIn('"appearance_evaluation": "HUMAN_REVIEW_REQUIRED"', sample)
        self.assertNotIn('"appearance_gates"', sample)


if __name__ == "__main__":
    unittest.main()
