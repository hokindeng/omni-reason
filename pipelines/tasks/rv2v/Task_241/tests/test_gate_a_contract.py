import json
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
DESIGN_ROOT = TASK_ROOT / "design"


def load_json(name: str) -> dict:
    with (DESIGN_ROOT / name).open(encoding="utf-8") as handle:
        return json.load(handle)


class GateAContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contract = load_json("2026-08-10-migration-gate-a-contract.json")
        cls.census = load_json("2026-08-10-trajectory-eligibility-census.json")
        cls.semantics = load_json("2026-08-10-algorithm-semantics.json")
        cls.admission = load_json("2026-08-11-gate-b-admission-census.json")

    def test_rv2v_five_part_contract_is_explicit(self) -> None:
        self.assertEqual(self.contract["modality"], "RV2V")
        self.assertEqual(self.contract["stage"], "migration-gate-a")
        self.assertEqual(
            set(self.contract["sample_contract"]),
            {
                "input_video.mp4",
                "target_video.mp4",
                "prompt.txt",
                "metadata.json",
                "reference/algorithm_demo.mp4",
                "reference/probe_legend.png",
            },
        )

    def test_all_algorithm_semantics_match_census(self) -> None:
        census_ids = [entry["algorithm"] for entry in self.census["algorithms"]]
        semantic_ids = [entry["id"] for entry in self.semantics["algorithms"]]
        self.assertEqual(len(census_ids), 30)
        self.assertEqual(len(set(census_ids)), 30)
        self.assertEqual(semantic_ids, census_ids)

        for entry in self.semantics["algorithms"]:
            for field in ("goal", "visible_inputs", "transition", "stop_and_output"):
                self.assertIsInstance(entry[field], str)
                self.assertTrue(entry[field].strip())

    def test_census_arithmetic(self) -> None:
        counts = self.census["counts"]
        algorithms = self.census["algorithms"]
        self.assertEqual(sum(item["count"] for item in algorithms), counts["total"])
        self.assertEqual(sum(item["length_lt_4"] for item in algorithms), counts["length_lt_4"])
        self.assertEqual(sum(item["eligible"] for item in algorithms), counts["eligible_length_ge_4"])
        self.assertEqual(
            counts["length_1"] + counts["length_2"] + counts["length_3"],
            counts["length_lt_4"],
        )
        reservation = self.census["planned_reference_reservation"]
        self.assertEqual(
            counts["eligible_length_ge_4"] - reservation["anchor_count"],
            reservation["pre_compatibility_target_upper_bound"],
        )
        self.assertEqual(
            reservation["anchors_per_algorithm"] * reservation["algorithm_count"],
            reservation["anchor_count"],
        )

    def test_short_histograms_are_complete(self) -> None:
        short_totals = {"1": 0, "2": 0, "3": 0}
        for item in self.census["algorithms"]:
            histogram = item.get("short_histogram", {})
            self.assertEqual(sum(histogram.values()), item["length_lt_4"])
            for length, count in histogram.items():
                short_totals[length] += count
        counts = self.census["counts"]
        self.assertEqual(short_totals["1"], counts["length_1"])
        self.assertEqual(short_totals["2"], counts["length_2"])
        self.assertEqual(short_totals["3"], counts["length_3"])

    def test_semantic_split_and_frame_totals(self) -> None:
        split = self.contract["semantic_split"]
        frames = self.contract["frame_contract"]
        self.assertEqual(split["minimum_trajectory_length"], 4)
        self.assertEqual(split["cut_ratios_percent"], [35, 50, 65])
        self.assertFalse(split["future_information_in_input"])
        self.assertEqual(sum(segment["frames"] for segment in frames["input_segments"]), 48)
        self.assertEqual(sum(segment["frames"] for segment in frames["target_segments"]), 48)

    def test_prompt_and_reference_guards_are_frozen(self) -> None:
        prompt = self.contract["prompt_contract"]
        reference = self.contract["reference_policy"]
        self.assertEqual(len(prompt["required_sections"]), 7)
        self.assertTrue(prompt["prohibited_instance_facts"])
        self.assertFalse(reference["anchors_are_targets"])
        self.assertEqual(reference["anchors_per_algorithm"], 8)
        self.assertIn("wrong-algorithm", reference["required_ablation"])

    def test_external_effects_are_not_authorized(self) -> None:
        self.assertTrue(
            all(value is False for value in self.contract["external_effects_authorized"].values())
        )

    def test_gate_b_admission_and_anchor_bank_are_exact(self) -> None:
        admission = self.admission
        self.assertEqual(admission["source_records"], 30000)
        self.assertEqual(admission["eligible_length_ge_4"], 29822)
        self.assertEqual(admission["anchor_count"], 240)
        self.assertEqual(admission["anchor_or_duplicate_exclusions"], 240)
        self.assertEqual(admission["admitted_targets"], 29582)
        self.assertEqual(len(admission["algorithms"]), 30)
        for row in admission["algorithms"]:
            self.assertEqual(len(row["anchors"]), 8)
            indices = [anchor["record_index"] for anchor in row["anchors"]]
            self.assertEqual(len(indices), len(set(indices)))
            self.assertEqual(
                sum(row["cut_ratio_counts"].values()),
                row["admitted_targets"],
            )


if __name__ == "__main__":
    unittest.main()
