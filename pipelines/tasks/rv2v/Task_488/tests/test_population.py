"""Regression tests for clock-shift duplicates and frame-level split isolation."""

import copy
import hashlib
import unittest
import numpy as np
from src.pipeline.population import (
    WindowPopulation,
    audit_sequence_deduplication,
    assign_observation_groups,
)


def day(release, offset):
    return {
        "release": release,
        "day": {
            "city": "BERLIN",
            "date": "2019-01-02",
            "split": "test",
            "day_type": "weekday",
        },
        "source": {
            "uri": "s3://fixture/" + str(release),
            "sha256": str(release % 10) * 64,
            "version_id": "fixture",
        },
        "channel_indices": list(range(8)),
        "source_channels": 9 if release == 2020 else 8,
        "frame_active_counts": [1] * 288,
        "frame_total_volume": list(range(1, 289)),
        "frame_active_mean_speed": [float(i % 256) for i in range(288)],
        "frame_sha256": [
            hashlib.sha256(("frame:" + str(i + offset)).encode()).hexdigest()
            for i in range(288)
        ],
        "eligible_starts": (
            list(range(265)) if release == 2021 else list(range(253, 265))
        ),
        "duplicate_starts": [] if release == 2021 else list(range(253)),
    }


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "schema": "task488-raw-inventory/2",
            "days": [day(2020, 12), day(2021, 0)],
            "window_stride": 1,
            "eligible_count": 277,
            "duplicate_count": 253,
            "split_counts": {"train": 0, "validation": 0, "test": 277},
            "sequence_deduplication": "sha256-of-24-normalized-frame-digests-v1",
        }

    def test_shifted_duplicate_removed_and_unique_continuation_retained(self):
        result = audit_sequence_deduplication(self.manifest)
        self.assertEqual(result["unique_sequences"], 277)
        self.assertEqual(result["exact_duplicates_removed"], 253)
        windows = WindowPopulation(self.manifest)
        self.assertEqual(windows[0]["source_release"], 2020)
        self.assertEqual(windows[12]["source_release"], 2021)
        self.assertEqual(len(windows[:20]), 20)
        for w in windows:
            start = w["start_frame"]
            self.assertEqual(
                w["input_mean_volume"], np.mean(np.arange(1, 289)[start : start + 12])
            )
            self.assertEqual(
                w["target_mean_volume"],
                np.mean(np.arange(1, 289)[start + 12 : start + 24]),
            )

    def test_unique_sequence_cannot_reuse_frames_from_another_split(self):
        self.manifest["days"][0]["day"]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "crosses split"):
            audit_sequence_deduplication(self.manifest)

    def test_adjacent_dates_with_repeated_observations_stay_together(self):
        first, second = day(2021, 0), day(2021, 276)
        first["day"].update(city="ANTWERP", date="2019-03-31", split="validation")
        second["day"].update(city="ANTWERP", date="2019-04-01", split="train")
        groups = assign_observation_groups([second, first])
        self.assertEqual(len(groups), 1)
        self.assertEqual(first["day"]["split"], "validation")
        self.assertEqual(second["day"]["split"], "validation")
        self.assertEqual(
            groups[0]["members"], [["ANTWERP", "2019-03-31"], ["ANTWERP", "2019-04-01"]]
        )

    def test_heldout_city_cannot_share_active_observations(self):
        first, second = day(2021, 0), day(2021, 276)
        second["day"]["city"] = "ANTWERP"
        with self.assertRaisesRegex(ValueError, "held-out city"):
            assign_observation_groups([first, second])

    def test_missing_candidate_and_wrong_preference_are_rejected(self):
        bad = copy.deepcopy(self.manifest)
        bad["days"][0]["duplicate_starts"].pop()
        with self.assertRaises(ValueError):
            WindowPopulation(bad)
        bad = copy.deepcopy(self.manifest)
        bad["days"][0]["eligible_starts"][0] = 0
        with self.assertRaises(ValueError):
            audit_sequence_deduplication(bad)


if __name__ == "__main__":
    unittest.main()
