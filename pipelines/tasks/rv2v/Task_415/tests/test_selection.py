from __future__ import annotations

import unittest

from src.pipeline.selection import METRICS, select_validation


def census(index: int, split: str) -> dict:
    low = {metric: float(index % 2) for metric in METRICS}
    high = {metric: float(100 - index % 2) for metric in METRICS}
    return {
        "session": f"Session_{index + 1:02d}",
        "activity": f"activity_{index:02d}",
        "split": split,
        "sequence_key": f"Session_{index + 1:02d}/activity_{index:02d}",
        "windows_sha256": f"{index + 1:064x}",
        "windows": [
            {
                "start_depth_index": index * 200,
                "end_depth_index": index * 200 + 80,
                **(low if index % 2 == 0 else high),
            },
            {
                "start_depth_index": index * 200 + 81,
                "end_depth_index": index * 200 + 161,
                **(high if index % 2 == 0 else low),
            },
        ],
    }


class SelectionTests(unittest.TestCase):
    def test_eight_samples_cover_distinct_sequences_splits_and_risk_tiers(self):
        result = select_validation(
            [census(index, "train" if index < 5 else "test") for index in range(8)]
        )
        samples = result["samples"]
        self.assertEqual(len(samples), 8)
        self.assertEqual(len({item["session"] for item in samples}), 8)
        self.assertEqual(len({item["activity"] for item in samples}), 8)
        self.assertEqual({item["split"] for item in samples}, {"train", "test"})
        self.assertTrue(result["coverage"]["required_risk_strata_complete"])
        self.assertEqual(len(result["selection_sha256"]), 64)

    def test_insufficient_distinct_sessions_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "distinct sessions"):
            select_validation([census(index, "train") for index in range(7)])


if __name__ == "__main__":
    unittest.main()
