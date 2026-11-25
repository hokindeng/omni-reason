from __future__ import annotations

import sys
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.contract import (
    OFFSETS,
    WINDOW_STARTS,
    shifted_indexes,
    target_indexes,
)
from src.pipeline.inventory import load_candidates


class GateBContractTest(unittest.TestCase):
    def test_full_roster_has_exact_continuous_primary_population(self) -> None:
        candidates, document = load_candidates(
            TASK_ROOT / "manifests" / "full_source_roster_v2.json"
        )
        self.assertEqual(document["total_valid_windows"], 16_986)
        self.assertEqual(len(candidates), 10_000)
        self.assertEqual(candidates[0].sample_ordinal, 1)
        self.assertEqual(candidates[-1].sample_ordinal, 10_000)
        self.assertEqual(len({row.scene_path for row in candidates}), 5_000)
        scenes = document["scenes"]
        self.assertEqual(len(scenes), 5_300)
        self.assertEqual(len({row["scene_path"] for row in scenes}), 5_300)
        self.assertEqual(
            {
                (split, role): sum(
                    row["task_split"] == split and row["role"] == role
                    for row in scenes
                )
                for split in ("train", "val", "test")
                for role in ("primary", "reserve")
            },
            {
                ("train", "primary"): 4_000,
                ("train", "reserve"): 240,
                ("val", "primary"): 500,
                ("val", "reserve"): 30,
                ("test", "primary"): 500,
                ("test", "reserve"): 30,
            },
        )

    def test_every_primary_target_frame_is_present_in_both_input_panels(self) -> None:
        candidates, _ = load_candidates(
            TASK_ROOT / "manifests" / "full_source_roster_v2.json"
        )
        self.assertEqual({row.offset for row in candidates}, set(OFFSETS))
        self.assertEqual({row.window_start for row in candidates}, set(WINDOW_STARTS))
        for row in candidates:
            self.assertTrue(
                set(target_indexes(row.window_start)).issubset(
                    shifted_indexes(row.window_start, row.offset)
                )
            )

    def test_superseded_gate_b_selection_is_not_current_contract(self) -> None:
        with self.assertRaises(ValueError):
            load_candidates(TASK_ROOT / "manifests" / "gate_b_selection_v1.json")

    def test_gate_b_v2_selection_is_fresh_and_covers_frozen_strata(self) -> None:
        candidates, document = load_candidates(
            TASK_ROOT / "manifests" / "gate_b_selection_v2.json"
        )
        self.assertEqual(len(candidates), 8)
        self.assertEqual(
            document["split_counts"], {"train": 4, "val": 2, "test": 2}
        )
        self.assertEqual({row.offset for row in candidates}, set(OFFSETS))
        self.assertEqual({row.window_start for row in candidates}, set(WINDOW_STARTS))
        self.assertEqual(len({row.scene_path for row in candidates}), 8)
        excluded = set(document["excluded_gate_a_demo_scenes"]) | set(
            document["excluded_superseded_formal_scenes"]
        )
        self.assertFalse({row.scene_path for row in candidates} & excluded)
        for row in candidates:
            self.assertTrue(
                set(target_indexes(row.window_start)).issubset(
                    shifted_indexes(row.window_start, row.offset)
                )
            )


if __name__ == "__main__":
    unittest.main()
