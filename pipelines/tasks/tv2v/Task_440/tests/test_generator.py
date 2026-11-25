from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from core.base import validate_metadata
from scripts.source_inventory import build_inventory
from src.generator import config
from src.generator.generator import build_sample, expected
from src.generator.render import force_directions, render_pair
from src.generator.simulation import frame_truth, reference_grid, trajectory

TEST_COMMIT = "a" * 40


class Task440GeneratorTest(unittest.TestCase):
    def test_source_inventory_freezes_complete_balanced_census(self) -> None:
        inventory = build_inventory()
        self.assertEqual(inventory["candidate_count"], 4096)
        self.assertEqual(inventory["candidate_index_range"], [0, 4095])
        self.assertEqual(
            inventory["materials"], {name: 1024 for name in config.MATERIALS}
        )
        self.assertEqual(
            inventory["load_types"], {name: 1024 for name in config.LOAD_TYPES}
        )
        self.assertEqual(len(inventory["material_load_cells"]), 16)
        self.assertEqual(set(inventory["material_load_cells"].values()), {256})
        self.assertEqual(len(inventory["records"]), 4096)

    def test_candidate_census_identity_and_balance(self) -> None:
        materials: Counter[str] = Counter()
        loads: Counter[str] = Counter()
        sources: set[str] = set()
        for index in range(config.EXPECTED_FULL_SAMPLES):
            candidate = config.candidate(index)
            materials[candidate.material] += 1
            loads[candidate.load_type] += 1
            sources.add(candidate.candidate_id)
        self.assertEqual(materials, {name: 1024 for name in config.MATERIALS})
        self.assertEqual(loads, {name: 1024 for name in config.LOAD_TYPES})
        self.assertEqual(len(sources), config.EXPECTED_FULL_SAMPLES)
        with self.assertRaises(ValueError):
            config.candidate(-1)
        with self.assertRaises(ValueError):
            config.candidate(config.EXPECTED_FULL_SAMPLES)

    def test_all_material_load_cells_have_nonzero_peak_strain(self) -> None:
        cells: set[tuple[str, str]] = set()
        for index in range(16):
            candidate = config.candidate(index)
            peak = frame_truth(candidate, 30)
            self.assertGreater(peak.maximum_strain, 0.025)
            cells.add((candidate.material, candidate.load_type))
        self.assertEqual(len(cells), 16)

    def test_gate_b_risk_set_covers_declared_strata(self) -> None:
        candidates = [config.candidate(index) for index in config.GATE_B_INDICES]
        self.assertEqual({item.material for item in candidates}, set(config.MATERIALS))
        self.assertEqual(
            {item.load_type for item in candidates}, set(config.LOAD_TYPES)
        )
        self.assertEqual(
            {item.intensity for item in candidates}, set(config.INTENSITIES)
        )

    def test_force_arrows_follow_authoritative_boundary_motion(self) -> None:
        reference = reference_grid()
        by_load = {
            config.candidate(index).load_type: config.candidate(index)
            for index in config.GATE_B_INDICES
        }
        for load_type in config.LOAD_TYPES:
            candidate = by_load[load_type]
            peak = frame_truth(candidate, 30)
            directions = force_directions(candidate)
            if load_type in {"tension", "compression"}:
                left_dx = sum(
                    peak.grid[row][0][0] - reference[row][0][0]
                    for row in range(config.GRID_ROWS)
                )
                right_dx = sum(
                    peak.grid[row][-1][0] - reference[row][-1][0]
                    for row in range(config.GRID_ROWS)
                )
                self.assertGreater(left_dx * directions[0][0], 0.0)
                self.assertGreater(right_dx * directions[1][0], 0.0)
            elif load_type == "shear":
                top_dx = sum(
                    peak.grid[0][column][0] - reference[0][column][0]
                    for column in range(config.GRID_COLUMNS)
                )
                bottom_dx = sum(
                    peak.grid[-1][column][0] - reference[-1][column][0]
                    for column in range(config.GRID_COLUMNS)
                )
                self.assertGreater(top_dx * directions[0][0], 0.0)
                self.assertGreater(bottom_dx * directions[1][0], 0.0)
            else:
                maximum_downward_displacement = max(
                    peak.grid[row][column][1] - reference[row][column][1]
                    for row in range(config.GRID_ROWS)
                    for column in range(config.GRID_COLUMNS)
                )
                self.assertGreater(maximum_downward_displacement, 0.0)
                self.assertEqual(directions, ((0, 1),))

    def test_trajectory_and_render_determinism(self) -> None:
        for index in config.GATE_B_INDICES:
            candidate = config.candidate(index)
            first = trajectory(candidate)
            second = trajectory(candidate)
            self.assertEqual(
                [item.summary() for item in first], [item.summary() for item in second]
            )
            self.assertEqual(first[0].maximum_strain, 0.0)
            input_frames, target_frames = render_pair(first, candidate)
            self.assertEqual(len(input_frames), config.NUM_FRAMES)
            self.assertEqual(len(target_frames), config.NUM_FRAMES)
            self.assertNotEqual(input_frames[30].tobytes(), target_frames[30].tobytes())

    def test_metadata_contract_and_reconstruction(self) -> None:
        candidate, _inputs, _targets, metadata = expected(47, TEST_COMMIT)
        validate_metadata(
            metadata, sample_id=config.sample_id(47), expected_commit=TEST_COMMIT
        )
        self.assertEqual(
            metadata["source"]["uri"], f"generator://Task_440/{candidate.candidate_id}"
        )
        self.assertEqual(len(metadata["optional"]["frame_truth"]), config.NUM_FRAMES)

    def test_four_file_resume_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = build_sample(root, index=15, commit=TEST_COMMIT, deep_media=True)
            second = build_sample(root, index=15, commit=TEST_COMMIT, deep_media=True)
            self.assertEqual(first["status"], "generated")
            self.assertEqual(second["status"], "skipped-valid-existing")
            self.assertEqual(first["file_sha256"], second["file_sha256"])
            prompt = root / config.sample_id(15) / "prompt.txt"
            prompt.write_text("tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_sample(root, index=15, commit=TEST_COMMIT)

    def test_metadata_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build_sample(root, index=0, commit=TEST_COMMIT)
            metadata_path = root / config.sample_id(0) / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["optional"]["material"] = "unknown"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_sample(root, index=0, commit=TEST_COMMIT)


if __name__ == "__main__":
    unittest.main()
