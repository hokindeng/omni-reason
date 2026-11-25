"""Tests for Task305 risk-stratified human-review selection."""

from __future__ import annotations

import unittest

from src.pipeline.population import RISK_STRATA, select_gate_b_cohort


class PopulationCohortTest(unittest.TestCase):
    def test_exact_eight_balanced_unique_samples(self) -> None:
        candidates = []
        for difficulty in ("Data_easy", "Data_hard"):
            for index in range(8):
                candidates.append(
                    {
                        "logical_id": f"Env{difficulty}{index}/{difficulty}/P000/lcam_front",
                        "environment": f"Env{difficulty}{index}",
                        "difficulty": difficulty,
                        "privacy_candidate_box_count": index,
                        "planar_span": index + 0.01,
                        "planar_path_length": index + 1.0,
                        "archive_bytes": 100 + index,
                    }
                )
        cohort = select_gate_b_cohort(candidates)
        self.assertEqual(len(cohort), 8)
        self.assertEqual(len({row["logical_id"] for row in cohort}), 8)
        self.assertEqual(
            {row["risk_stratum"] for row in cohort},
            {label for label, _, _ in RISK_STRATA},
        )
        self.assertEqual(
            sum(row["difficulty"] == "Data_easy" for row in cohort), 4
        )
        self.assertEqual(
            sum(row["difficulty"] == "Data_hard" for row in cohort), 4
        )

    def test_insufficient_difficulty_fails_closed(self) -> None:
        candidates = [
            {
                "logical_id": f"Env{index}/Data_easy/P000/lcam_front",
                "environment": f"Env{index}",
                "difficulty": "Data_easy",
                "privacy_candidate_box_count": 0,
                "planar_span": 1,
                "planar_path_length": 1,
                "archive_bytes": 1,
            }
            for index in range(8)
        ]
        with self.assertRaisesRegex(ValueError, "four Data_hard"):
            select_gate_b_cohort(candidates)


if __name__ == "__main__":
    unittest.main()
