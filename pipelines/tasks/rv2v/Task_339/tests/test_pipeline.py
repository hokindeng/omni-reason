from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]
sys.path.insert(0, str(TASK_ROOT / "scripts"))

from src.pipeline import TASK_ID, TASK_NAME, build_mapping, load_selection, sample_segment  # noqa: E402
from build_full_semantic_manifest import ANOMALIES, balanced_assignment  # noqa: E402


class Task339PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.selection_path = TASK_ROOT / "design" / "gate_b_full_scope_selection_v5.json"
        self.selection = load_selection(self.selection_path)

    def test_selection_has_twelve_canonical_samples(self) -> None:
        records = self.selection["formal_validation"]
        self.assertEqual(len(records), 12)
        self.assertEqual([item["ordinal"] for item in records], list(range(1, 13)))
        expected = [f"{TASK_ID}_{TASK_NAME}_{index:09d}" for index in range(1, 13)]
        self.assertEqual(len(set(expected)), 12)
        self.assertEqual(
            {item["anomaly"] for item in records},
            {"speed-up", "slow-down", "pause", "mixed"},
        )

    def test_every_mapping_is_monotonic_and_preserves_identity_endpoints(self) -> None:
        for record in self.selection["formal_validation"]:
            mapping = build_mapping(record)
            self.assertEqual(len(mapping), record["target_frames"])
            self.assertEqual(mapping[0], 0)
            self.assertEqual(mapping[-1], record["target_frames"] - 1)
            self.assertTrue(all(a <= b for a, b in zip(mapping, mapping[1:])))
            self.assertLessEqual(max(b - a for a, b in zip(mapping, mapping[1:])), 2)
            self.assertNotEqual(mapping, list(range(record["target_frames"])))

    def test_reference_is_different_episode_in_same_task_block(self) -> None:
        for record in self.selection["formal_validation"]:
            self.assertNotEqual(record["target_episode"], record["reference_episode"])
            self.assertEqual(record["target_episode"] // 550, record["task_block"])
            self.assertEqual(record["reference_episode"] // 550, record["task_block"])
            self.assertTrue(record["task_family_id"])
            self.assertTrue(record["action_archetype"])

    def test_pause_is_bounded(self) -> None:
        for record in self.selection["formal_validation"]:
            self.assertGreaterEqual(record["pause_frames"], 0)
            self.assertLessEqual(record["pause_frames"], 30)
            if record["pause_frames"]:
                self.assertIsNotNone(record["pause_phase"])

    def test_v5_has_machine_enforced_obvious_contrast(self) -> None:
        for record in self.selection["formal_validation"]:
            self.assertEqual(record["strength_version"], "semantic-full-max-v5")
            self.assertGreaterEqual(record["timing_distance_margin"], 0.08)
            self.assertGreaterEqual(
                max(
                    record["maximum_phase_boundary_shift_frames"],
                    record["pause_frames"],
                ),
                30,
            )
            self.assertGreaterEqual(record["cumulative_lead_lag_frames"], 30)
            if record["anomaly"] in {"speed-up", "mixed"}:
                self.assertLessEqual(record["primary_duration_ratio"], 0.6)
            if record["anomaly"] == "slow-down":
                self.assertGreaterEqual(record["primary_duration_ratio"], 1.9)
            if record["anomaly"] in {"pause", "mixed"}:
                self.assertEqual(record["pause_frames"], 30)

    def test_v5_source_pairs_match_major_action_topology(self) -> None:
        for record in self.selection["formal_validation"]:
            quality = record["source_pair_quality"]
            screening = record["source_pair_screening"]
            self.assertTrue(quality["pass"])
            self.assertLessEqual(quality["duration_ratio"], 1.05)
            self.assertLessEqual(quality["normalized_trajectory_rmse"], 0.12)
            self.assertLessEqual(quality["path_efficiency_ratio"], 1.10)
            self.assertLessEqual(quality["reversal_count_difference"], 4)
            self.assertEqual(len(record["major_action_topology"]), 5)
            self.assertEqual(screening["decision"], "PASS_AUTOMATED")
            self.assertTrue(screening["major_action_sequence_matches"])
            self.assertFalse(screening["gratuitous_motion_observed"])
            self.assertFalse(screening["independent_extra_major_action_observed"])

    def test_v5_validation_is_a_twelve_unit_view_of_the_frozen_full(self) -> None:
        records = self.selection["formal_validation"]
        self.assertEqual(self.selection["expected_full_units"], 11_556)
        self.assertEqual(
            self.selection["full_manifest_digest"],
            "498ab0ee9ba0ee6c399d646a78b2937a8d0fd75a5f40f00a8f4db88ef250aef6",
        )
        self.assertEqual(len({record["full_output_ordinal"] for record in records}), 12)
        self.assertEqual(len({record["task_block"] for record in records}), 12)
        self.assertEqual(len({record["action_archetype"] for record in records}), 11)

    def test_prompt_is_concise_generic_and_has_no_unresolved_fields(self) -> None:
        template = (TASK_ROOT / "prompt_v1.txt").read_text(encoding="utf-8")
        rendered = template.format(
            task_description="press the switch",
            anomaly_description="one action phase is too slow",
        )
        self.assertGreater(len(rendered), 400)
        self.assertLess(len(rendered), 900)
        self.assertIn("press the switch", rendered)
        self.assertIn("equal in frame count", rendered)
        self.assertNotIn("red block", rendered.lower())
        self.assertNotIn("blue pad", rendered.lower())
        self.assertNotIn("right gripper", rendered.lower())
        self.assertNotIn("{anomaly_description}", rendered)
        self.assertNotIn("{task_description}", rendered)

    def test_source_inventory_totals(self) -> None:
        inventory = json.loads((
            TASK_ROOT / "source_manifests" / "2026-08-28_full-source-inventory.json"
        ).read_text())
        self.assertEqual(inventory["object_count"], len(inventory["objects"]))
        self.assertEqual(inventory["object_count"], 215)
        self.assertEqual(inventory["total_bytes"], sum(item["bytes"] for item in inventory["objects"]))
        self.assertEqual(inventory["revision"], "1287871839fae2296bc27b88a5457c3e1eba8e1f")

    def test_full_scope_catalog_and_census(self) -> None:
        catalog = json.loads((TASK_ROOT / "design" / "task_catalog.json").read_text())
        source_census = json.loads((
            TASK_ROOT / "eval" / "2026-08-28_full-scope-census.json"
        ).read_text())
        census = json.loads((
            TASK_ROOT / "eval" / "2026-08-29_full-semantic-census-v5.json"
        ).read_text())
        self.assertEqual(catalog["task_count"], 50)
        self.assertEqual(catalog["episode_count"], 27_500)
        self.assertEqual([item["task_block"] for item in catalog["tasks"]], list(range(50)))
        self.assertEqual(source_census["accepted_episode_count"], 27_500)
        self.assertEqual(source_census["phase_anchor_pass_count"], 27_500)
        self.assertEqual(census["candidate_episode_count"], 27_500)
        self.assertEqual(census["accepted_sample_count"], 11_556)
        self.assertEqual(census["excluded_episode_count"], 15_944)
        self.assertEqual(census["task_block_count"], 35)
        self.assertEqual(
            census["anomaly_distribution"],
            {"mixed": 2889, "pause": 2889, "slow-down": 2889, "speed-up": 2889},
        )
        self.assertTrue(census["pass"])

    def test_full_policy_is_digest_bound_and_explicit_about_exclusions(self) -> None:
        policy = json.loads((
            TASK_ROOT / "design" / "full_semantic_policy_v5.json"
        ).read_text())
        census = json.loads((
            TASK_ROOT / "eval" / "2026-08-29_full-semantic-census-v5.json"
        ).read_text())
        self.assertEqual(policy["accepted_sample_count"], 11_556)
        self.assertEqual(len(policy["covered_task_blocks"]), 35)
        self.assertEqual(len(policy["excluded_task_blocks"]), 15)
        self.assertEqual(
            sorted(policy["covered_task_blocks"] + policy["excluded_task_blocks"]),
            list(range(50)),
        )
        self.assertEqual(policy["full_manifest_digest"], census["manifest_digest"])
        self.assertEqual(policy["census_digest"], census["census_digest"])

    def test_balanced_assignment_is_complete_and_deterministic(self) -> None:
        dummy = {anomaly: {} for anomaly in ANOMALIES}
        available = {
            10: {"speed-up": {}},
            11: {"slow-down": {}, "pause": {}},
            12: {"pause": {}, "mixed": {}},
            13: dummy,
        }
        first = balanced_assignment(available, capacity_per_anomaly=1)
        second = balanced_assignment(available, capacity_per_anomaly=1)
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(available))
        self.assertEqual(sorted(first.values()), sorted(ANOMALIES))

    def test_sample_segment(self) -> None:
        self.assertEqual(sample_segment(5, 5, 3), [5, 5, 5])
        values = sample_segment(0, 9, 6)
        self.assertEqual((values[0], values[-1]), (0, 9))
        self.assertTrue(all(a <= b for a, b in zip(values, values[1:])))


if __name__ == "__main__":
    unittest.main()
