from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from core.base import validate_metadata
from src.generator import config
from src.generator.generator import build_metadata, build_sample
from src.generator.physics import (
    branch_volume,
    construct_scenario,
    invert_branch_volume,
    solve_common_height,
    total_volume,
    validate_scenario,
)
from src.generator.render import render_frames

TEST_COMMIT = "a" * 40


class Task409GeneratorTest(unittest.TestCase):
    def test_full_stratification_contract(self) -> None:
        cells: Counter[tuple[int, str, bool]] = Counter()
        outcomes: Counter[bool] = Counter()
        branch_counts: Counter[int] = Counter()
        difficulties: Counter[str] = Counter()
        for candidate_index in range(config.EXPECTED_FULL_SAMPLES):
            stratum = config.candidate_stratum(candidate_index)
            cells[(stratum.branch_count, stratum.difficulty, stratum.overflow)] += 1
            outcomes[stratum.overflow] += 1
            branch_counts[stratum.branch_count] += 1
            difficulties[stratum.difficulty] += 1
        self.assertEqual(outcomes, {True: 1500, False: 8500})
        self.assertEqual(branch_counts, {2: 2500, 3: 2500, 4: 2500, 5: 2500})
        self.assertEqual(
            difficulties,
            {"easy": 3334, "medium": 3333, "hard": 3333},
        )
        self.assertEqual(len(cells), 24)
        self.assertEqual(
            sorted(cells.values()),
            [125] * 12 + [708] * 8 + [709] * 4,
        )

    def test_original_1200_candidate_mapping_is_preserved(self) -> None:
        for candidate_index in range(config.LEGACY_COMPATIBLE_SAMPLES):
            offset = candidate_index % config.STRATIFICATION_PERIOD
            outcome_slot = offset % config.OUTCOME_SLOTS_PER_CELL
            cell_index = offset // config.OUTCOME_SLOTS_PER_CELL
            expected_branch = config.BRANCH_COUNTS[
                cell_index // len(config.DIFFICULTIES)
            ]
            expected_difficulty = config.DIFFICULTIES[
                cell_index % len(config.DIFFICULTIES)
            ]
            stratum = config.candidate_stratum(candidate_index)
            self.assertEqual(stratum.branch_count, expected_branch)
            self.assertEqual(stratum.difficulty, expected_difficulty)
            self.assertEqual(stratum.outcome_slot, outcome_slot)
            self.assertEqual(
                stratum.overflow,
                outcome_slot < config.OVERFLOW_SLOTS_PER_CELL,
            )

    def test_candidate_identity_and_bounds(self) -> None:
        self.assertEqual(
            config.sample_id(0),
            "Task_409_communicating_vessels_water_level_000000000",
        )
        self.assertEqual(config.candidate_seed(9999), 409009999)
        with self.assertRaises(ValueError):
            config.candidate_seed(-1)
        with self.assertRaises(ValueError):
            config.candidate_seed(config.EXPECTED_FULL_SAMPLES)

    def test_analytic_integrals_and_fixed_root_inversion(self) -> None:
        scenario = construct_scenario(719)
        for branch in scenario.branches:
            for fraction in (0.0, 0.17, 0.5, 0.83, 1.0):
                height = branch.rim_height * fraction
                restored = invert_branch_volume(branch, branch_volume(branch, height))
                self.assertAlmostEqual(restored, height, places=9)
        restored_common = solve_common_height(
            scenario.branches,
            total_volume(scenario.branches, scenario.analytic_final_height),
        )
        self.assertAlmostEqual(
            restored_common, scenario.analytic_final_height, places=9
        )

    def test_representative_physics_determinism_and_contract(self) -> None:
        for candidate_index in config.GATE_B_INDICES:
            first = construct_scenario(candidate_index)
            second = construct_scenario(candidate_index)
            validate_scenario(first)
            self.assertEqual(first.optional_json(), second.optional_json())
            cut = first.trajectory[config.INPUT_FRAMES - 1]
            self.assertTrue(cut.pouring)
            self.assertGreaterEqual(
                max(cut.branch_heights) - min(cut.branch_heights),
                config.MIN_INPUT_CUT_LEVEL_SPREAD,
            )
            final = first.trajectory[-1]
            self.assertEqual(max(final.branch_heights) - min(final.branch_heights), 0.0)
            self.assertGreater(
                first.rate_witness.narrow_peak_rise_per_second,
                first.rate_witness.wide_peak_rise_per_second,
            )

    def test_overflow_event_matches_analytic_capacity_crossing(self) -> None:
        for candidate_index in (0, 80, 160, 240, 720, 960):
            scenario = construct_scenario(candidate_index)
            self.assertEqual(scenario.outcome, "overflow")
            observed = next(
                state.frame_index
                for state in scenario.trajectory
                if state.spilled_volume > config.VOLUME_TOLERANCE
            )
            self.assertEqual(observed, scenario.analytic_overflow_frame)
            self.assertEqual(
                scenario.spill_branch_index,
                min(
                    range(scenario.branch_count),
                    key=lambda index: scenario.branches[index].rim_height,
                ),
            )

    def test_render_split_spill_and_final_static_state(self) -> None:
        for candidate_index in (0, 23, 160, 719):
            scenario = construct_scenario(candidate_index)
            rendered = render_frames(scenario)
            self.assertEqual(len(rendered.input_frames), config.INPUT_FRAMES)
            self.assertEqual(len(rendered.target_frames), config.TARGET_FRAMES)
            self.assertEqual(
                bool(rendered.spill_frames), scenario.outcome == "overflow"
            )
            self.assertTrue(
                all(
                    frame.tobytes() == rendered.target_frames[-1].tobytes()
                    for frame in rendered.target_frames[-10:]
                )
            )

    def test_metadata_12_exact_truth(self) -> None:
        scenario = construct_scenario(719)
        rendered = render_frames(scenario)
        metadata = build_metadata(scenario, rendered, commit=TEST_COMMIT)
        validate_metadata(
            metadata,
            sample_id=config.sample_id(719),
            expected_commit=TEST_COMMIT,
            require_1_2=True,
        )
        self.assertEqual(
            metadata["source"]["uri"],
            f"generator://{config.TASK_ID}/{scenario.candidate_id}",
        )
        self.assertEqual(
            len(metadata["optional"]["trajectory"]), config.TOTAL_FRAMES
        )
        self.assertEqual(metadata["media"]["input"]["num_frames"], 24)
        self.assertEqual(metadata["media"]["target"]["num_frames"], 48)

    def test_four_file_build_resume_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = build_sample(
                root, candidate_index=0, commit=TEST_COMMIT, deep_media=True
            )
            second = build_sample(
                root, candidate_index=0, commit=TEST_COMMIT, deep_media=True
            )
            self.assertEqual(first["status"], "generated")
            self.assertEqual(second["status"], "skipped-valid-existing")
            self.assertEqual(first["file_sha256"], second["file_sha256"])
            prompt = root / config.sample_id(0) / "prompt.txt"
            prompt.write_text("tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_sample(root, candidate_index=0, commit=TEST_COMMIT)

    def test_full_codec_census_worst_static_candidate(self) -> None:
        self.assertLess(
            config.FULL_CODEC_CENSUS_MAX_DECODED_FINAL_STATIC_MEAN_ABS,
            config.MAX_DECODED_FINAL_STATIC_MEAN_ABS,
        )
        with tempfile.TemporaryDirectory() as temporary:
            result = build_sample(
                Path(temporary),
                candidate_index=config.FULL_CODEC_CENSUS_MAX_STATIC_CANDIDATE_INDEX,
                commit=TEST_COMMIT,
                deep_media=True,
            )
        self.assertLessEqual(
            result["media"]["maximum_decoded_final_static_mean_abs"],
            config.MAX_DECODED_FINAL_STATIC_MEAN_ABS,
        )

    def test_same_machine_d3_bytes(self) -> None:
        with (
            tempfile.TemporaryDirectory() as left_text,
            tempfile.TemporaryDirectory() as right_text,
        ):
            left = Path(left_text)
            right = Path(right_text)
            for candidate_index in config.D3_INDICES:
                first = build_sample(
                    left, candidate_index=candidate_index, commit=TEST_COMMIT
                )
                second = build_sample(
                    right, candidate_index=candidate_index, commit=TEST_COMMIT
                )
                self.assertEqual(first["file_sha256"], second["file_sha256"])


if __name__ == "__main__":
    unittest.main()
