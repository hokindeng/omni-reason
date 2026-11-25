from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from core.base import validate_metadata
from src.generator import config
from src.generator.generator import build_metadata, build_sample
from src.generator.models import construct_scene, validate_scene
from src.generator.render import render_frames

TEST_COMMIT = "a" * 40


class Task618GeneratorTest(unittest.TestCase):
    def test_release_configuration_and_population(self) -> None:
        task_config = json.loads(
            (Path(__file__).resolve().parents[1] / "task-config.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(config.PIPELINE_VERSION, "0.1.0")
        self.assertEqual(task_config["source"]["version"], config.PIPELINE_VERSION)
        self.assertEqual(task_config["source"]["candidate_count"], 1024)
        cells = Counter()
        base_cells = Counter()
        for candidate_index in range(config.EXPECTED_FULL_SAMPLES):
            stratum = config.candidate_stratum(candidate_index)
            cells[
                (
                    stratum.product.key,
                    stratum.camera.key,
                    stratum.scenario,
                    stratum.variant.key,
                )
            ] += 1
            base_cells[(stratum.product.key, stratum.camera.key, stratum.scenario)] += 1
        self.assertEqual(len(cells), 1024)
        self.assertEqual(set(cells.values()), {1})
        self.assertEqual(len(base_cells), 128)
        self.assertEqual(set(base_cells.values()), {8})

    def test_candidate_bounds(self) -> None:
        with self.assertRaises(ValueError):
            config.candidate_seed(-1)
        with self.assertRaises(ValueError):
            config.candidate_seed(config.EXPECTED_FULL_SAMPLES)

    def test_scene_and_render_determinism(self) -> None:
        for candidate_index in (0, 161, 330, 491, 532, 693, 862, 1023):
            first = construct_scene(candidate_index)
            second = construct_scene(candidate_index)
            validate_scene(first)
            self.assertEqual(first.optional_json(), second.optional_json())
            first_render = render_frames(first)
            second_render = render_frames(second)
            self.assertEqual(first_render.input_frame_sha256, second_render.input_frame_sha256)
            self.assertEqual(first_render.target_frame_sha256, second_render.target_frame_sha256)
            self.assertEqual(first_render.measurement_states, second_render.measurement_states)

    def test_negative_and_boundary_behavior(self) -> None:
        clear = render_frames(construct_scene(0))
        marker_dropout = render_frames(construct_scene(8))
        severe_occlusion = render_frames(construct_scene(16))
        boundary = render_frames(construct_scene(24))
        self.assertEqual(set(clear.measurement_states), {"measured"})
        self.assertEqual(set(boundary.measurement_states), {"measured"})
        self.assertIn("marker-invalid", marker_dropout.measurement_states)
        self.assertIn("measured", marker_dropout.measurement_states)
        self.assertIn("product-severely-occluded", severe_occlusion.measurement_states)
        self.assertIn("measured", severe_occlusion.measurement_states)

    def test_metadata_12_exact_truth(self) -> None:
        scene = construct_scene(26)
        rendered = render_frames(scene)
        metadata = build_metadata(scene, rendered, commit=TEST_COMMIT)
        validate_metadata(
            metadata,
            sample_id=config.sample_id(26),
            expected_commit=TEST_COMMIT,
            require_1_2=True,
        )
        self.assertEqual(
            metadata["source"]["uri"],
            f"generator://{config.TASK_ID}/{scene.candidate_id}",
        )
        self.assertEqual(metadata["optional"]["dimensions_cm"]["height"], scene.product.height_cm)

    def test_four_file_build_resume_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = build_sample(root, candidate_index=1, commit=TEST_COMMIT, deep_media=True)
            second = build_sample(root, candidate_index=1, commit=TEST_COMMIT, deep_media=True)
            self.assertEqual(first["status"], "generated")
            self.assertEqual(second["status"], "skipped-valid-existing")
            self.assertEqual(first["file_sha256"], second["file_sha256"])
            prompt = root / config.sample_id(1) / "prompt.txt"
            prompt.write_text("tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_sample(root, candidate_index=1, commit=TEST_COMMIT)

    def test_codec_quality_and_same_machine_d3(self) -> None:
        with (
            tempfile.TemporaryDirectory() as left_text,
            tempfile.TemporaryDirectory() as right_text,
        ):
            left = Path(left_text)
            right = Path(right_text)
            for candidate_index in (0, 8, 16, 24):
                first = build_sample(
                    left,
                    candidate_index=candidate_index,
                    commit=TEST_COMMIT,
                    deep_media=True,
                )
                second = build_sample(
                    right,
                    candidate_index=candidate_index,
                    commit=TEST_COMMIT,
                    deep_media=False,
                )
                self.assertEqual(first["file_sha256"], second["file_sha256"])
                self.assertGreaterEqual(
                    first["media"]["minimum_input_psnr_db"],
                    config.MIN_DECODED_PSNR_DB,
                )
                self.assertGreaterEqual(
                    first["media"]["minimum_target_psnr_db"],
                    config.MIN_DECODED_PSNR_DB,
                )
                self.assertLessEqual(
                    first["media"]["maximum_outside_overlay_mean_abs"],
                    config.MAX_DECODED_OUTSIDE_MEAN_ABS,
                )


if __name__ == "__main__":
    unittest.main()
