"""Tests for exact complete merging of full visual-audit shards."""

import importlib.util
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = TASK_ROOT / "scripts" / "merge_full_visual_audit_shards.py"
SPEC = importlib.util.spec_from_file_location("merge_full_visual_audit_shards", SCRIPT_PATH)
MERGER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MERGER)


def plan():
    value = {
        "schema": "task316-gigahands-full-materialization-plan/2",
        "source_unit_count": 4,
        "source_units": [{"unit_id": f"unit-{index}"} for index in range(4)],
    }
    value["plan_digest"] = MERGER.digest(value)
    return value


def report(plan_value, shard_index, records):
    value = {
        "schema": MERGER.SOURCE_SCHEMA,
        "plan_digest": plan_value["plan_digest"],
        "materialization_plan": "/builder/plan.json",
        "rgb_root": "/builder/rgb",
        "hand_root": "/builder/hand",
        "shard": {"count": 2, "index": shard_index},
        "runtime": {"test": "1"},
        "visual_alignment_sampling": {"method": "test"},
        "face_screening": {"enabled": False},
        "thresholds_frozen": False,
        "privacy_human_disposition_complete": False,
        "text_screening_complete": False,
        "plan_source_unit_count": 4,
        "source_unit_count": len(records),
        "measured_unit_count": sum(row["status"] == "measured" for row in records),
        "excluded_unit_count": sum(row["status"] == "excluded" for row in records),
        "error_counts": {},
        "records": records,
        "elapsed_seconds": 2.0 + shard_index,
    }
    value["report_digest"] = MERGER.digest(value)
    return value


def loaded(value, index):
    return {"path": f"/builder/shard-{index}.json", "sha256": str(index) * 64, "report": value}


class VisualAuditMergeTest(unittest.TestCase):
    def test_merges_complete_shards_back_into_plan_order(self):
        plan_value = plan()
        zero = report(
            plan_value,
            0,
            [
                {"unit_id": "unit-0", "status": "measured", "error": None},
                {"unit_id": "unit-2", "status": "measured", "error": None},
            ],
        )
        one = report(
            plan_value,
            1,
            [
                {"unit_id": "unit-1", "status": "measured", "error": None},
                {"unit_id": "unit-3", "status": "measured", "error": None},
            ],
        )
        merged = MERGER.merge_reports(
            plan_value, [loaded(one, 1), loaded(zero, 0)]
        )
        self.assertEqual(
            [record["unit_id"] for record in merged["records"]],
            ["unit-0", "unit-1", "unit-2", "unit-3"],
        )
        self.assertEqual(merged["source_unit_count"], 4)

    def test_rejects_incomplete_shard_set(self):
        plan_value = plan()
        zero = report(
            plan_value,
            0,
            [
                {"unit_id": "unit-0", "status": "measured", "error": None},
                {"unit_id": "unit-2", "status": "measured", "error": None},
            ],
        )
        with self.assertRaisesRegex(ValueError, "incomplete"):
            MERGER.merge_reports(plan_value, [loaded(zero, 0)])


if __name__ == "__main__":
    unittest.main()
