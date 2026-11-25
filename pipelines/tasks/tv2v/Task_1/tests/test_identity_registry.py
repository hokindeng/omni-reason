from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.identity import format_sample_id
from src.pipeline import config as defaults
from src.pipeline.global_stream import (
    SCHEMA_VERSION,
    file_sha256,
    ordered_profile_ids,
    validate_candidate_manifest,
)
from src.pipeline.pipeline import TaskPipeline, window_bounds
from src.pipeline.registry import load_registries


class IdentityTests(unittest.TestCase):
    def test_zero_is_first_id(self) -> None:
        self.assertEqual(
            format_sample_id(0),
            "Task_1_medical_segmentation_000000000",
        )

    def test_nine_digit_upper_bound(self) -> None:
        self.assertEqual(
            format_sample_id(999_999_999),
            "Task_1_medical_segmentation_999999999",
        )

    def test_invalid_indices_are_rejected(self) -> None:
        for value in (-1, True, 1_000_000_000):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    format_sample_id(value)

    def test_case_stack_retains_short_multi_frame_case(self) -> None:
        self.assertEqual(window_bounds(7, 60, 60, 2), [(0, 7)])
        self.assertEqual(window_bounds(19, 60, 60), [])


class RegistryTests(unittest.TestCase):
    def test_frozen_registry_counts_and_mapping(self) -> None:
        bundle = load_registries()
        self.assertEqual(len(bundle.profiles_by_id), 26)
        self.assertEqual(len(bundle.sources_by_id), 21)
        self.assertEqual(
            bundle.profiles_by_id["M-028"]["source_id"],
            "lits_msd_task03",
        )
        self.assertNotIn("M-078", bundle.profiles_by_id)
        self.assertNotIn("M-130", bundle.profiles_by_id)

    @patch("src.pipeline.pipeline.boto3.client")
    def test_publication_is_blocked_until_all_adapters_exist(self, _client) -> None:
        with self.assertRaisesRegex(RuntimeError, "all frozen Task_1 profiles"):
            TaskPipeline(
                {
                    "stage": "validation",
                    "pr_number": 195,
                    "head_sha": "a" * 40,
                }
            )

    @patch("src.pipeline.pipeline.boto3.client")
    def test_reference_only_profile_uses_canonical_pointer(self, _client) -> None:
        pipeline = TaskPipeline({"stage": "local", "profile_id": "M-003"})
        self.assertEqual(
            pipeline._canonical_source_uri("images/149.png"),
            (
                "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                "Task_1_medical_segmentation_data-pipeline/"
                "sources/cvc300/SOURCE_POINTER.json"
            ),
        )

    @patch("src.pipeline.pipeline.boto3.client")
    def test_profile_offset_produces_global_sample_id(self, _client) -> None:
        pipeline = TaskPipeline(
            {
                "stage": "local",
                "profile_id": "M-003",
                "sample_index_offset": 130,
            }
        )
        self.assertEqual(
            pipeline._sample_id(0),
            "Task_1_medical_segmentation_000000130",
        )

    @patch("src.pipeline.pipeline.boto3.client")
    def test_physical_source_can_read_canonical_raw_and_keep_origin(
        self, _client
    ) -> None:
        pipeline = TaskPipeline(
            {
                "stage": "local",
                "profile_id": "M-028",
                "use_canonical_raw": True,
            }
        )
        self.assertEqual(
            pipeline._runtime_source_uri(),
            (
                "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                "Task_1_medical_segmentation_data-pipeline/"
                "sources/lits_msd_task03/"
            ),
        )
        self.assertEqual(
            pipeline._original_source_object_uri(
                "Task03_Liver/imagesTr/liver_0.nii.gz"
            ),
            (
                "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
                "Task_1_lits_liver_tumor_segmentation_data-pipeline/"
                "Task03_Liver/imagesTr/liver_0.nii.gz"
            ),
        )

    def test_hcc_seg_without_referenced_series_keeps_exact_z_geometry(self) -> None:
        def frame(z_position: float) -> SimpleNamespace:
            return SimpleNamespace(
                PlanePositionSequence=[
                    SimpleNamespace(
                        ImagePositionPatient=[0.0, 0.0, z_position]
                    )
                ]
            )

        dataset = SimpleNamespace(
            PerFrameFunctionalGroupsSequence=[
                frame(-176.0),
                frame(-178.5),
                frame(-176.0),
            ]
        )
        self.assertIsNone(TaskPipeline._hcc_referenced_series(dataset))
        self.assertEqual(
            TaskPipeline._hcc_seg_z_positions(dataset),
            [-178.5, -176.0],
        )

    def test_hcc_segment_labels_survive_case_specific_number_shift(self) -> None:
        values = TaskPipeline._hcc_segment_values(
            {
                1: "Liver",
                2: "Mass",
                3: "Necrosis",
                4: "Portal vein",
                5: "Abdominal aorta",
            },
            {
                "portal_vein": {
                    "source": {"dicom_segment_label": "Portal vein"}
                },
                "abdominal_aorta": {
                    "source": {"dicom_segment_label": "Abdominal aorta"}
                },
            },
        )
        self.assertEqual(values["portal_vein"], {4})
        self.assertEqual(values["abdominal_aorta"], {5})

    def test_complete_global_candidate_manifest(self) -> None:
        registries = load_registries()
        ranges = []
        next_index = 0
        for profile_id in ordered_profile_ids(registries):
            ranges.append(
                {
                    "profile_id": profile_id,
                    "start_index": next_index,
                    "candidate_count": 1,
                    "end_index_exclusive": next_index + 1,
                }
            )
            next_index += 1
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "COMPLETE",
            "pipeline_version": defaults.PIPELINE_VERSION,
            "source_read_mode": "canonical_raw",
            "raw_manifest_sha256": registries.source_registry[
                "raw_copy_dry_run"
            ]["manifest_uncompressed_sha256"],
            "profile_registry_sha256": file_sha256(defaults.PROFILE_REGISTRY),
            "source_registry_sha256": file_sha256(defaults.SOURCE_REGISTRY),
            "profile_count": len(ranges),
            "total_candidate_count": next_index,
            "profile_ranges": ranges,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            observed = validate_candidate_manifest(
                path,
                registries,
                defaults.PROFILE_REGISTRY,
                defaults.SOURCE_REGISTRY,
            )
        self.assertEqual(observed["total_candidate_count"], 26)


if __name__ == "__main__":
    unittest.main()
