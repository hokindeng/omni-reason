from __future__ import annotations

import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from core.base import validate_metadata
from src.generator import config
from src.generator.generator import build_metadata, build_sample
from src.generator.models import ShapeSpec
from src.generator.physics import (
    shape_area,
    solve_cut_for_fraction,
    submerged_area,
)
from src.generator.render import _target_center, render_analytic_final, render_frames
from src.generator.scene import construct_scene, validate_scene

TEST_COMMIT = "a" * 40


class Task408GeneratorTest(unittest.TestCase):
    def test_full_factorial_and_result_balance(self) -> None:
        primary: Counter[str] = Counter()
        difficulty: Counter[str] = Counter()
        shapes: Counter[str] = Counter()
        liquids: Counter[str] = Counter()
        object_outcomes: Counter[str] = Counter()
        cells: Counter[tuple[str, str, str, str]] = Counter()
        for candidate_index in range(config.EXPECTED_FULL_SAMPLES):
            scene = construct_scene(candidate_index)
            validate_scene(scene)
            primary[scene.primary_outcome] += 1
            difficulty[scene.difficulty] += 1
            shapes[scene.shape_kind] += 1
            liquids[scene.liquid.key] += 1
            object_outcomes.update(item.outcome for item in scene.objects)
            for item in scene.objects:
                if item.outcome == "float":
                    discrete_peak = max(
                        _target_center(item, frame_index)
                        for frame_index in range(config.DYNAMIC_TARGET_FRAMES)
                    )
                    self.assertGreaterEqual(
                        discrete_peak - item.final_center_y,
                        3.0,
                    )
            cells[
                (
                    scene.primary_outcome,
                    scene.difficulty,
                    scene.shape_kind,
                    scene.liquid.key,
                )
            ] += 1
        self.assertEqual(primary, config.EXPECTED_PRIMARY_COUNTS)
        self.assertEqual(difficulty, config.EXPECTED_DIFFICULTY_COUNTS)
        self.assertEqual(shapes, config.EXPECTED_SHAPE_COUNTS)
        self.assertEqual(liquids, config.EXPECTED_LIQUID_COUNTS)
        self.assertEqual(object_outcomes, config.EXPECTED_OBJECT_OUTCOME_COUNTS)
        self.assertEqual(len(cells), config.STRATIFICATION_PERIOD)
        self.assertEqual(Counter(cells.values()), config.EXPECTED_CELL_FREQUENCIES)

    def test_legacy_mapping_preserved_and_extension_permuted(self) -> None:
        for candidate_index in range(config.LEGACY_POPULATION_SAMPLES):
            self.assertEqual(
                config.stratification_offset(candidate_index),
                candidate_index % config.STRATIFICATION_PERIOD,
            )
        extension_cycle = [
            config.stratification_offset(config.LEGACY_POPULATION_SAMPLES + offset)
            for offset in range(config.STRATIFICATION_PERIOD)
        ]
        self.assertEqual(set(extension_cycle), set(range(config.STRATIFICATION_PERIOD)))

    def test_candidate_bounds(self) -> None:
        with self.assertRaises(ValueError):
            config.candidate_seed(-1)
        with self.assertRaises(ValueError):
            config.candidate_seed(config.EXPECTED_FULL_SAMPLES)

    def test_shape_areas_and_fixed_root(self) -> None:
        shapes = (
            ShapeSpec("rectangle", 30.0, 24.0),
            ShapeSpec("circle", 30.0, 30.0),
            ShapeSpec("triangle", 30.0, 24.0),
        )
        self.assertAlmostEqual(shape_area(shapes[0]), 720.0)
        self.assertAlmostEqual(shape_area(shapes[1]), math.pi * 225.0)
        self.assertAlmostEqual(shape_area(shapes[2]), 360.0)
        for shape in shapes:
            for fraction in (0.25, 0.5, 0.765, 0.92):
                cut, error = solve_cut_for_fraction(shape, fraction)
                self.assertLessEqual(error, config.MAX_AREA_FRACTION_ERROR)
                self.assertAlmostEqual(
                    submerged_area(shape, cut) / shape_area(shape),
                    fraction,
                    places=9,
                )

    def test_representative_scene_determinism_and_contract(self) -> None:
        for candidate_index in config.GATE_B_CANDIDATE_INDICES:
            first = construct_scene(candidate_index)
            second = construct_scene(candidate_index)
            validate_scene(first)
            self.assertEqual(first.optional_json(), second.optional_json())
            for item in first.objects:
                if item.outcome == "hover":
                    self.assertEqual(item.density_ratio, 1.0)
                else:
                    self.assertFalse(
                        config.AMBIGUITY_LOW
                        <= item.density_ratio
                        <= config.AMBIGUITY_HIGH
                    )

    def test_render_contact_volume_and_exact_static_final(self) -> None:
        for candidate_index in (0, 8, 11, 49, 74, 83, 1080, 5000, 9999):
            scene = construct_scene(candidate_index)
            rendered = render_frames(scene)
            self.assertTrue(rendered.final_state_pixel_exact)
            self.assertTrue(rendered.final_static_frames_identical)
            self.assertLessEqual(
                rendered.maximum_volume_residual_px2,
                config.MAX_VOLUME_RESIDUAL_PX2,
            )
            self.assertEqual(rendered.target_surface_y[0], scene.initial_surface_y)
            self.assertEqual(
                rendered.ripple_amplitude_px[-config.FINAL_STATIC_FRAMES :],
                (0.0,) * config.FINAL_STATIC_FRAMES,
            )

    def test_every_visible_text_style_is_enlarged_and_fits(self) -> None:
        previous_sizes = {
            "title": 10,
            "badge": 9,
            "header": 10,
            "label": 9,
            "value": 10,
            "texture": 8,
            "hint": 8,
        }
        current_sizes = {
            "title": config.TITLE_FONT_SIZE,
            "badge": config.BADGE_FONT_SIZE,
            "header": config.LEGEND_HEADER_FONT_SIZE,
            "label": config.LEGEND_LABEL_FONT_SIZE,
            "value": config.LEGEND_VALUE_FONT_SIZE,
            "texture": config.LEGEND_TEXTURE_FONT_SIZE,
            "hint": config.LEGEND_HINT_FONT_SIZE,
        }
        for name, size in current_sizes.items():
            self.assertGreater(size, previous_sizes[name])
            self.assertGreaterEqual(size, config.MIN_VISIBLE_FONT_SIZE)

        seen_materials: set[str] = set()
        for candidate_index in range(config.STRATIFICATION_PERIOD):
            scene = construct_scene(candidate_index)
            render_analytic_final(scene)
            seen_materials.update(item.material.key for item in scene.objects)
        self.assertEqual(seen_materials, set(config.MATERIALS))

    def test_metadata_12_exact_truth(self) -> None:
        scene = construct_scene(83)
        rendered = render_frames(scene)
        metadata = build_metadata(scene, rendered, commit=TEST_COMMIT)
        validate_metadata(
            metadata,
            sample_id=config.sample_id(83),
            expected_commit=TEST_COMMIT,
            require_1_2=True,
        )
        self.assertEqual(
            metadata["source"]["uri"],
            f"generator://{config.TASK_ID}/{scene.candidate_id}",
        )
        self.assertEqual(metadata["optional"]["stratum"]["object_count"], 2)
        self.assertTrue(metadata["optional"]["render_trace"]["final_state_pixel_exact"])

    def test_four_file_build_resume_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = build_sample(
                root, candidate_index=11, commit=TEST_COMMIT, deep_media=True
            )
            second = build_sample(
                root, candidate_index=11, commit=TEST_COMMIT, deep_media=True
            )
            self.assertEqual(first["status"], "generated")
            self.assertEqual(second["status"], "skipped-valid-existing")
            self.assertEqual(first["file_sha256"], second["file_sha256"])
            prompt = root / config.sample_id(11) / "prompt.txt"
            prompt.write_text("tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_sample(root, candidate_index=11, commit=TEST_COMMIT)

    def test_known_full_codec_regressions_have_exact_static_decode(self) -> None:
        self.assertEqual(config.MAX_DECODED_FINAL_TRANSITION_ABS, 0)
        self.assertEqual(config.MAX_DECODED_FINAL_TRANSITION_MEAN_ABS, 0.0)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for candidate_index in config.CODEC_REGRESSION_INDICES:
                result = build_sample(
                    root,
                    candidate_index=candidate_index,
                    commit=TEST_COMMIT,
                    deep_media=True,
                )
                media = result["media"]
                self.assertTrue(media["decoded_final_static_frames_identical"])
                self.assertEqual(
                    media["decoded_first_static_transition_max_abs"], 0
                )
                self.assertEqual(
                    media["decoded_first_static_transition_mean_abs"], 0.0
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
