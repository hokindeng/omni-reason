from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import compute_sample_fingerprint, validate_metadata
from src.pipeline.config import (
    FRAME_COUNT,
    HEIGHT,
    PROMPT,
    TASK_ID,
    TASK_NAME,
    WIDTH,
    PipelineConfig,
)
from src.pipeline.eligibility import evaluate_candidate
from src.pipeline.pipeline import _metrics_pass
from src.pipeline.source import SourceExample
from src.pipeline.video import RoundTripMetrics, render_pair


class ValidationPrefixTests(unittest.TestCase):
    def test_workflow_35_run_prefix(self) -> None:
        from scripts.audit_gate_b import expected_validation_s3_uri

        run_id = "a" * 64
        self.assertEqual(
            expected_validation_s3_uri(290, "b" * 40, run_id),
            (
                "s3://__OMNI_TV2V_BUCKET__/validation/"
                "Task_64_object_permanence_repair/"
                f"runs/{run_id}/gate-b/"
            ),
        )

    def test_legacy_pr_head_prefix_remains_readable(self) -> None:
        from scripts.audit_gate_b import expected_validation_s3_uri

        head = "b" * 40
        self.assertEqual(
            expected_validation_s3_uri(248, head, None),
            (
                "s3://__OMNI_TV2V_BUCKET__/validation/"
                "Task_64_object_permanence_repair/"
                f"pr-248/{head}/gate-b/"
            ),
        )

    def test_invalid_run_id_fails_closed(self) -> None:
        from scripts.audit_gate_b import expected_validation_s3_uri

        with self.assertRaisesRegex(ValueError, "64-character lowercase"):
            expected_validation_s3_uri(290, "b" * 40, "not-a-run-id")


def synthetic_example(ambiguous: bool = False) -> SourceExample:
    segmentations = np.zeros((FRAME_COUNT, HEIGHT, WIDTH), dtype=np.uint8)
    for frame_index in range(FRAME_COUNT):
        left = 8 + frame_index
        segmentations[frame_index, 20:28, left : left + 8] = 1
    if ambiguous:
        segmentations[7, 70:78, 70:78] = 2
        segmentations[17, 70:78, 70:78] = 2
    num_instances = 2 if ambiguous else 1
    visibility = np.zeros((num_instances, FRAME_COUNT), dtype=np.uint16)
    for instance_index in range(num_instances):
        visibility[instance_index] = 4 * np.count_nonzero(
            segmentations == instance_index + 1,
            axis=(1, 2),
        )
    video = np.full((FRAME_COUNT, HEIGHT, WIDTH, 3), 120, dtype=np.uint8)
    video[segmentations == 1] = np.array([220, 20, 20], dtype=np.uint8)
    if ambiguous:
        video[segmentations == 2] = np.array([20, 20, 220], dtype=np.uint8)
    image_positions = np.zeros((num_instances, FRAME_COUNT, 2), dtype=np.float32)
    image_positions[0, :, 0] = np.linspace(0.1, 0.7, FRAME_COUNT)
    image_positions[0, :, 1] = 0.5
    return SourceExample(
        split="train",
        dataset_index=0,
        video_name="video_00000",
        visibility=visibility,
        segmentations=segmentations,
        video=video,
        image_positions=image_positions,
        collision_frames=np.array([0, 13, 25], dtype=np.int32),
        collision_instances=np.array(
            [[0, 65535], [0, 65535], [0, 65535]],
            dtype=np.uint16,
        ),
    )


class EligibilityTests(unittest.TestCase):
    def test_eligible_candidate_and_render_preservation(self) -> None:
        example = synthetic_example()
        decision = evaluate_candidate(example)
        self.assertEqual(decision.status, "eligible")
        self.assertEqual(decision.selected_instance_index, 0)
        self.assertEqual(decision.source_visibility_pixels_by_frame[0], 256)
        self.assertEqual(decision.output_mask_pixels_by_frame[0], 64)
        self.assertEqual(decision.object_collision_frames_zero_based, ())
        rendered = render_pair(example.video, example.segmentations, decision)
        self.assertTrue(np.array_equal(rendered.target_frames, example.video))
        for frame_index in list(range(8)) + list(range(17, FRAME_COUNT)):
            self.assertTrue(
                np.array_equal(
                    rendered.input_frames[frame_index], example.video[frame_index]
                )
            )
        self.assertFalse(np.array_equal(rendered.input_frames[12], example.video[12]))

    def test_ambiguous_second_disappearance_is_excluded(self) -> None:
        decision = evaluate_candidate(synthetic_example(ambiguous=True))
        self.assertEqual(decision.status, "excluded")
        self.assertEqual(decision.reason, "ambiguous_natural_disappearance")

    def test_invalid_segmentation_id_is_excluded(self) -> None:
        example = synthetic_example()
        example.segmentations[0, 0, 0] = 2
        decision = evaluate_candidate(example)
        self.assertEqual(decision.status, "excluded")
        self.assertEqual(decision.reason, "invalid_segmentation_id")

    def test_object_collision_excludes_background_and_guard_frames(self) -> None:
        example = synthetic_example()
        example = replace(
            example,
            visibility=np.vstack(
                [
                    example.visibility,
                    np.zeros((1, FRAME_COUNT), dtype=np.uint16),
                ]
            ),
            image_positions=np.concatenate(
                [
                    example.image_positions,
                    np.zeros((1, FRAME_COUNT, 2), dtype=np.float32),
                ],
                axis=0,
            ),
            collision_frames=np.array([0, 13, 13, 25], dtype=np.int32),
            collision_instances=np.array(
                [[0, 1], [0, 65535], [0, 1], [0, 1]],
                dtype=np.uint16,
            ),
        )
        decision = evaluate_candidate(example)
        self.assertEqual(decision.status, "eligible")
        self.assertEqual(decision.object_collision_frames_zero_based, (12,))


class MetadataTests(unittest.TestCase):
    def test_zero_based_identity_and_fingerprint(self) -> None:
        sample_id = f"{TASK_ID}_{TASK_NAME}_000000000"
        commit = "a" * 40
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "kubric_movi_a_128x128_1.0.0",
                "split": "train",
                "sample_id": "movi_a/train/video_00000",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/example#train/video_00000",
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": 12.0,
                    "num_frames": FRAME_COUNT,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": 12.0,
                    "num_frames": FRAME_COUNT,
                },
            },
            "pipeline": {
                "name": "Task_64_test",
                "version": "0.1.0",
                "commit": commit,
            },
            "optional": {"stable": True},
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        validate_metadata(
            metadata,
            sample_id,
            expected_commit=commit,
            require_1_2=True,
        )
        self.assertEqual(len(metadata["identity"]["sample_fingerprint"]), 64)

    def test_pipeline_commit_is_provenance_not_logical_identity(self) -> None:
        sample_id = f"{TASK_ID}_{TASK_NAME}_000000000"
        metadata = {
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "kubric_movi_a_128x128_1.0.0",
                "split": "train",
                "sample_id": "movi_a/train/video_00000",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/example#train/video_00000",
            },
            "optional": {"stable": True},
        }
        first = {
            **metadata,
            "pipeline": {"commit": "a" * 40},
            "sample_id": sample_id,
        }
        second = {
            **metadata,
            "pipeline": {"commit": "b" * 40},
            "sample_id": sample_id,
        }
        self.assertEqual(
            compute_sample_fingerprint(first),
            compute_sample_fingerprint(second),
        )

    def test_historical_metadata_1_1_remains_readable_only(self) -> None:
        sample_id = f"{TASK_ID}_{TASK_NAME}_000000000"
        metadata = {
            "schema_version": "1.1",
            "sample_id": sample_id,
            "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
            "source": {
                "dataset": "kubric_movi_a_128x128_1.0.0",
                "split": "train",
                "sample_id": "movi_a/train/video_00000",
                "uri": "s3://__OMNI_TV2V_BUCKET__/raw/example#train/video_00000",
            },
            "media": {
                role: {
                    "file": f"{role}_video.mp4",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "fps": 12.0,
                    "num_frames": FRAME_COUNT,
                }
                for role in ("input", "target")
            },
            "pipeline": {"name": "Task_64_test", "version": "0.1.0"},
            "optional": {"stable": True},
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        validate_metadata(metadata, sample_id)
        with self.assertRaisesRegex(ValueError, "requires Metadata 1.2"):
            validate_metadata(metadata, sample_id, require_1_2=True)

    def test_prompt_bytes_are_frozen(self) -> None:
        expected = hashlib.sha256((PROMPT + "\n").encode("utf-8")).hexdigest()
        self.assertEqual(
            expected,
            "75d099672742119a9e9891f436cc8469a7ed64048639af4409513d02bba544d7",
        )

    def test_config_rejects_negative_output_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = PipelineConfig(
                dataset_root=root,
                output_root=root / "out",
                manifest_path=root / "manifest.json",
                candidate_indices=(-1,),
            )
            with self.assertRaisesRegex(ValueError, "non-negative"):
                config.validate()

    def test_formal_generation_requires_full_pipeline_commit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for commit in (None, "abc1234", "A" * 40):
                with self.subTest(commit=commit):
                    config = PipelineConfig(
                        dataset_root=root,
                        output_root=root / "out",
                        manifest_path=root / "manifest.json",
                        pipeline_commit=commit,
                    )
                    with self.assertRaisesRegex(
                        ValueError, "full lowercase pipeline_commit"
                    ):
                        config.validate()

    def test_quality_contract_uses_luma_gates_and_rgb_safeguard(self) -> None:
        self.assertTrue(
            _metrics_pass(
                RoundTripMetrics(
                    minimum_rgb_psnr_db=37.0,
                    minimum_bt601_luma_psnr_db=45.0,
                    minimum_bt601_luma_ssim=0.995,
                )
            )
        )
        self.assertFalse(
            _metrics_pass(
                RoundTripMetrics(
                    minimum_rgb_psnr_db=34.999,
                    minimum_bt601_luma_psnr_db=45.0,
                    minimum_bt601_luma_ssim=0.999,
                )
            )
        )
        self.assertFalse(
            _metrics_pass(
                RoundTripMetrics(
                    minimum_rgb_psnr_db=50.0,
                    minimum_bt601_luma_psnr_db=39.999,
                    minimum_bt601_luma_ssim=0.999,
                )
            )
        )
        self.assertFalse(
            _metrics_pass(
                RoundTripMetrics(
                    minimum_rgb_psnr_db=50.0,
                    minimum_bt601_luma_psnr_db=float("nan"),
                    minimum_bt601_luma_ssim=0.999,
                )
            )
        )
        self.assertFalse(
            _metrics_pass(
                RoundTripMetrics(
                    minimum_rgb_psnr_db=50.0,
                    minimum_bt601_luma_psnr_db=45.0,
                    minimum_bt601_luma_ssim=0.989,
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
