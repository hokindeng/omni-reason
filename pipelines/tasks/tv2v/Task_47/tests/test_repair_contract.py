from __future__ import annotations

import csv
import unittest
from pathlib import Path

from src.pipeline.catalog import load_candidates
from src.pipeline.config import DEFAULT_LEDGER, EXPECTED_CANDIDATES
from src.pipeline.pipeline import TaskPipeline


PIPELINE_ROOT = Path(__file__).resolve().parents[1]


class RepairContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.candidates = load_candidates(DEFAULT_LEDGER)

    def test_repaired_ledger_identity_and_counts(self) -> None:
        self.assertEqual(len(self.candidates), EXPECTED_CANDIDATES)
        self.assertEqual(self.candidates[0].sample_id, "Task_47_depth_estimation_000000000")
        self.assertEqual(self.candidates[-1].sample_id, "Task_47_depth_estimation_000005639")
        self.assertEqual(
            sum(candidate.segment_frames for candidate in self.candidates), 714_494
        )

    def test_all_audited_nyu_sources_are_explicit_exclusions(self) -> None:
        path = PIPELINE_ROOT / "config/source_ledger.csv"
        rows = list(csv.DictReader(path.read_text().splitlines()))
        corrupt = [
            row
            for row in rows
            if row["dataset"] == "NYU_Depth_V2_raw"
            and row["exclusion_reason"].startswith("frozen Raw ZIP contains truncated")
        ]
        self.assertEqual(len(corrupt), 118)
        included_ids = {
            candidate.source_id
            for candidate in self.candidates
            if candidate.dataset == "NYU_Depth_V2_raw"
        }
        self.assertTrue(all(row["source_id"] not in included_ids for row in corrupt))

    def test_frame_router_supports_noncontiguous_resume_subset(self) -> None:
        selected = tuple(self.candidates[index] for index in (2985, 2987))
        expected = {
            frame_index: (2985 if frame_index < 19 else 2987 if frame_index >= 38 else None)
            for frame_index in range(56)
        }
        cursor = 0
        for frame_index in range(56):
            candidate, cursor = TaskPipeline._candidate_for_frame(
                selected, frame_index, cursor
            )
            self.assertEqual(
                None if candidate is None else candidate.index,
                expected[frame_index],
            )


if __name__ == "__main__":
    unittest.main()
