from __future__ import annotations

import sys
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import SOURCE_RAW_PREFIX  # noqa: E402
from src.pipeline.models import Candidate  # noqa: E402


def row(*, structural_eligible: bool) -> dict[str, object]:
    return {
        "logical_motion": "taco_brush__eraser__plate_20231027_056",
        "raw_key": f"{SOURCE_RAW_PREFIX}taco/example/motion_v1.parquet",
        "raw_version_id": "version-1",
        "raw_size": 123,
        "raw_sha256": "a" * 64,
        "fps": 30.0,
        "frame_count": 117,
        "object_names": ["tool", "target"],
        "object_asset_ids": ["067", "125"],
        "structural_eligible": structural_eligible,
    }


class CandidateTest(unittest.TestCase):
    def test_contact_ineligible_source_is_still_a_task331_candidate(self) -> None:
        candidate = Candidate.from_motion_row(12, row(structural_eligible=False))
        self.assertFalse(candidate.source_contact_eligible)
        self.assertEqual(candidate.tool_asset_id, "067")
        self.assertEqual(candidate.target_asset_id, "125")
        self.assertTrue(candidate.sample_id.endswith("_000000012"))

    def test_semantic_role_order_is_required(self) -> None:
        value = row(structural_eligible=True)
        value["object_names"] = ["target", "tool"]
        with self.assertRaisesRegex(ValueError, "exactly"):
            Candidate.from_motion_row(0, value)


if __name__ == "__main__":
    unittest.main()
