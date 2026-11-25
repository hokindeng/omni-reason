from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from core.base import validate_metadata
from src.generator import config
from src.generator.generator import build_metadata, build_sample
from src.generator.render import render_frames
from src.generator.scene import construct_scene, validate_scene

TEST_COMMIT = "a" * 40


class Task306GeneratorTest(unittest.TestCase):
    def test_release_configuration_is_consistent(self) -> None:
        task_config = json.loads(
            (Path(__file__).resolve().parents[1] / "task-config.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(config.PIPELINE_VERSION, "0.2.0")
        self.assertEqual(task_config["source"]["version"], config.PIPELINE_VERSION)
        self.assertEqual(
            task_config["media"]["codec"],
            "libx264_yuv420p_crf0_all_intra_bitexact",
        )
        self.assertEqual(task_config["sampling"]["pilot_count"], 8)

    def test_full_stratification_contract(self) -> None:
        outcomes = Counter()
        cells = Counter()
        for candidate_index in range(config.EXPECTED_FULL_SAMPLES):
            stratum = config.candidate_stratum(candidate_index)
            outcomes[stratum.outcome] += 1
            cells[
                (
                    stratum.reflection_count,
                    stratum.mirror_count,
                    stratum.angle_precision_degrees,
                )
            ] += 1
        self.assertEqual(outcomes, {"target": 8000, "absorber": 1000, "boundary": 1000})
        self.assertEqual(len(cells), 96)
        self.assertEqual(min(cells.values()), 100)
        self.assertEqual(max(cells.values()), 110)

    def test_candidate_bounds(self) -> None:
        with self.assertRaises(ValueError):
            config.candidate_seed(-1)
        with self.assertRaises(ValueError):
            config.candidate_seed(config.EXPECTED_FULL_SAMPLES)

    def test_representative_scene_determinism_and_contract(self) -> None:
        for candidate_index in (0, 8, 9, 290, 640, 950, 9999):
            first = construct_scene(candidate_index)
            second = construct_scene(candidate_index)
            validate_scene(first)
            self.assertEqual(first.optional_json(), second.optional_json())
            self.assertEqual(
                first.solution.reflection_count, first.requested_reflection_count
            )
            self.assertEqual(first.solution.termination, first.outcome)
            self.assertLess(first.solution.total_length, config.MAX_VISIBLE_DISTANCE)

    def test_render_timing_and_target_state(self) -> None:
        for candidate_index in (0, 8, 9, 950):
            scene = construct_scene(candidate_index)
            rendered = render_frames(scene)
            self.assertTrue(
                all(
                    rendered.input_frames[index].tobytes()
                    == rendered.target_frames[index].tobytes()
                    for index in range(config.EMITTER_ON_FRAME)
                )
            )
            self.assertTrue(
                all(
                    count > 0
                    for count in rendered.changed_pixel_counts[
                        config.EMITTER_ON_FRAME :
                    ]
                )
            )
            self.assertEqual(
                rendered.target_activation_frame is not None,
                scene.outcome == "target",
            )

    def test_metadata_12_exact_truth(self) -> None:
        scene = construct_scene(950)
        rendered = render_frames(scene)
        metadata = build_metadata(scene, rendered, commit=TEST_COMMIT)
        validate_metadata(
            metadata,
            sample_id=config.sample_id(950),
            expected_commit=TEST_COMMIT,
            require_1_2=True,
        )
        self.assertEqual(
            metadata["source"]["uri"],
            f"generator://{config.TASK_ID}/{scene.candidate_id}",
        )
        self.assertEqual(len(metadata["optional"]["ray_solution"]["segments"]), 7)

    def test_four_file_build_resume_and_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = build_sample(
                root, candidate_index=9, commit=TEST_COMMIT, deep_media=True
            )
            second = build_sample(
                root, candidate_index=9, commit=TEST_COMMIT, deep_media=True
            )
            self.assertEqual(first["status"], "generated")
            self.assertEqual(second["status"], "skipped-valid-existing")
            self.assertEqual(first["file_sha256"], second["file_sha256"])
            prompt = root / config.sample_id(9) / "prompt.txt"
            prompt.write_text("tampered\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_sample(root, candidate_index=9, commit=TEST_COMMIT)

    def test_full_discovered_codec_quality_regression(self) -> None:
        self.assertEqual(config.X264_CRF, 0)
        self.assertEqual(config.COLORS["beam_outer"], (227, 86, 73))
        self.assertEqual(config.COLORS["beam_inner"], (248, 223, 138))
        with tempfile.TemporaryDirectory() as temporary:
            for candidate_index in (306, 2228, 5399):
                with self.subTest(candidate_index=candidate_index):
                    result = build_sample(
                        Path(temporary),
                        candidate_index=candidate_index,
                        commit=TEST_COMMIT,
                        deep_media=True,
                    )
                    self.assertGreaterEqual(
                        result["media"]["minimum_input_psnr_db"],
                        config.MIN_DECODED_PSNR_DB,
                    )
                    self.assertGreaterEqual(
                        result["media"]["minimum_target_psnr_db"],
                        config.MIN_DECODED_PSNR_DB,
                    )
                    self.assertLessEqual(
                        result["media"]["maximum_outside_overlay_mean_abs"],
                        config.MAX_DECODED_OUTSIDE_MEAN_ABS,
                    )

    def test_same_machine_d3_bytes(self) -> None:
        with (
            tempfile.TemporaryDirectory() as left_text,
            tempfile.TemporaryDirectory() as right_text,
        ):
            left = Path(left_text)
            right = Path(right_text)
            for candidate_index in (0, 8, 950):
                first = build_sample(
                    left, candidate_index=candidate_index, commit=TEST_COMMIT
                )
                second = build_sample(
                    right, candidate_index=candidate_index, commit=TEST_COMMIT
                )
                self.assertEqual(first["file_sha256"], second["file_sha256"])


if __name__ == "__main__":
    unittest.main()
