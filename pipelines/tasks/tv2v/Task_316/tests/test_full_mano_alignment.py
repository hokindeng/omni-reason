"""Tests for Full MANO-to-official-3D alignment metrics."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

from src.pipeline.mano import (  # noqa: E402
    BimanualFrameIndex,
    FrameParameterIndex,
    ManoMeshSequence,
)


TASK_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = TASK_ROOT / "scripts" / "audit_full_mano_alignment.py"
SPEC = importlib.util.spec_from_file_location("audit_full_mano_alignment", SCRIPT_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)
MERGE_PATH = TASK_ROOT / "scripts" / "merge_full_mano_audit_shards.py"
MERGE_SPEC = importlib.util.spec_from_file_location(
    "merge_full_mano_audit_shards", MERGE_PATH
)
MERGER = importlib.util.module_from_spec(MERGE_SPEC)
MERGE_SPEC.loader.exec_module(MERGER)


def synthetic_plan():
    value = {
        "schema": "task316-gigahands-full-materialization-plan/2",
        "source_unit_count": 2,
        "source_units": [{"unit_id": "unit-0"}, {"unit_id": "unit-1"}],
    }
    value["plan_digest"] = AUDIT.digest(value)
    return value


def shard_report(plan, index):
    value = {
        "schema": AUDIT.SCHEMA,
        "plan_digest": plan["plan_digest"],
        "materialization_plan": "/builder/plan.json",
        "hand_root": "/builder/hand",
        "shard": {"count": 2, "index": index},
        "runtime": {"torch": "test"},
        "model_identity": {"mano": "test"},
        "thresholds_frozen": False,
        "plan_source_unit_count": 2,
        "source_unit_count": 1,
        "measured_unit_count": 1,
        "excluded_unit_count": 0,
        "error_counts": {},
        "records": [
            {"unit_id": f"unit-{index}", "status": "measured", "error": None}
        ],
        "elapsed_seconds": 1.0,
    }
    value["report_digest"] = AUDIT.digest(value)
    return value


class FullManoAlignmentTest(unittest.TestCase):
    def test_compares_union_parameter_rows_to_exact_dense_frames(self):
        frame_index = BimanualFrameIndex(
            entries=(
                FrameParameterIndex(frame=1, left_index=0, right_index=None),
                FrameParameterIndex(frame=3, left_index=1, right_index=1),
            )
        )
        joints = np.zeros((2, 21, 3), dtype=np.float64)
        joints[0] = [1.0, 2.0, 3.0]
        joints[1] = [4.0, 5.0, 6.0]
        mesh = ManoMeshSequence(
            side="left",
            vertices=np.zeros((2, 778, 3)),
            joints=joints,
            faces=np.zeros((1538, 3), dtype=np.int64),
        )
        dense = np.zeros((5, 21, 4), dtype=np.float64)
        dense[1, :, :3] = joints[0]
        dense[3, :, :3] = joints[1]
        dense[[1, 3], :, 3] = 1.0
        summary = AUDIT.summarize_side(frame_index, mesh, dense, "left")
        self.assertEqual(summary["compared_frame_count"], 2)
        self.assertEqual(summary["compared_point_count"], 42)
        self.assertEqual(summary["maximum_error_mm"], 0.0)

    def test_rejects_chosen_frame_outside_dense_prefix(self):
        frame_index = BimanualFrameIndex(
            entries=(FrameParameterIndex(frame=5, left_index=0, right_index=None),)
        )
        mesh = ManoMeshSequence(
            side="left",
            vertices=np.zeros((1, 778, 3)),
            joints=np.zeros((1, 21, 3)),
            faces=np.zeros((1538, 3), dtype=np.int64),
        )
        dense = np.zeros((5, 21, 4), dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "beyond"):
            AUDIT.summarize_side(frame_index, mesh, dense, "left")

    def test_shards_are_complete_and_disjoint(self):
        units = list(range(9))
        shards = [AUDIT.select_shard_units(units, 4, index) for index in range(4)]
        self.assertEqual(shards, [[0, 4, 8], [1, 5], [2, 6], [3, 7]])

    def test_merges_complete_mano_shards_in_plan_order(self):
        plan = synthetic_plan()
        loaded = [
            {
                "path": f"/builder/shard-{index}.json",
                "sha256": str(index) * 64,
                "report": shard_report(plan, index),
            }
            for index in (1, 0)
        ]
        merged = MERGER.merge_reports(plan, loaded)
        self.assertEqual(
            [record["unit_id"] for record in merged["records"]],
            ["unit-0", "unit-1"],
        )


if __name__ == "__main__":
    unittest.main()
