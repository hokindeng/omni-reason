from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import (
    compute_sample_fingerprint,
    publish_sample,
    sample_exists,
    validate_metadata,
)
from src.pipeline.config import FINAL_S3_URI, VALIDATION_S3_URI
from src.pipeline.pipeline import Candidate, TaskPipeline


COMMIT = "1" * 40
RUN_ID = "2" * 64


def valid_metadata() -> dict:
    metadata = {
        "schema_version": "1.2",
        "sample_id": "Task_13_novel_view_generation_000000001",
        "task": {
            "id": "Task_13",
            "name": "novel_view_generation",
            "modality": "v2v",
        },
        "source": {
            "dataset": "fixture",
            "split": "train",
            "sample_id": "source-1",
            "uri": "s3://fixture/source-1",
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": 640,
                "height": 640,
                "fps": 10.0,
                "num_frames": 18,
            },
            "target": {
                "file": "target_video.mp4",
                "width": 640,
                "height": 640,
                "fps": 10.0,
                "num_frames": 36,
            },
        },
        "pipeline": {
            "name": "novel_view_generation",
            "version": "1.1.0",
            "commit": COMMIT,
        },
        "optional": {
            "source_family": "ABO",
            "view_count": 2,
        },
        "identity": {
            "sample_fingerprint": "",
        },
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


class MetadataAndPublicationTests(unittest.TestCase):
    def test_metadata_1_2_binds_full_commit(self) -> None:
        metadata = valid_metadata()
        validate_metadata(
            metadata,
            sample_id=metadata["sample_id"],
            expected_commit=COMMIT,
        )
        changed = copy.deepcopy(metadata)
        changed["pipeline"]["commit"] = "3" * 40
        with self.assertRaisesRegex(ValueError, "expected generation commit"):
            validate_metadata(changed, expected_commit=COMMIT)

    def test_fingerprint_excludes_pipeline_provenance(self) -> None:
        metadata = valid_metadata()
        changed = copy.deepcopy(metadata)
        changed["pipeline"]["commit"] = "3" * 40
        self.assertEqual(
            compute_sample_fingerprint(metadata),
            compute_sample_fingerprint(changed),
        )

    def test_validation_and_final_are_separate_versioned_namespaces(self) -> None:
        pipeline = TaskPipeline.__new__(TaskPipeline)
        pipeline.generation_run_id = RUN_ID
        pipeline.pr_number = 999
        pipeline.head_sha = COMMIT
        pipeline.approved_merge_commit = COMMIT
        pipeline.pipeline_commit = COMMIT
        pipeline.stage = "validation"
        self.assertEqual(
            pipeline._publication_uri(),
            f"{VALIDATION_S3_URI}/runs/{RUN_ID}/gate-b",
        )
        pipeline.stage = "final"
        self.assertEqual(
            pipeline._publication_uri(),
            f"{FINAL_S3_URI}/runs/{RUN_ID}/full",
        )

    def test_formal_namespaces_require_run_identity(self) -> None:
        pipeline = TaskPipeline.__new__(TaskPipeline)
        pipeline.generation_run_id = None
        pipeline.pr_number = 999
        pipeline.head_sha = COMMIT
        pipeline.approved_merge_commit = COMMIT
        pipeline.pipeline_commit = COMMIT
        pipeline.stage = "validation"
        with self.assertRaisesRegex(ValueError, "generation_run_id"):
            pipeline._publication_uri()

    def test_first_n_and_sparse_selection_preserve_candidate_order(self) -> None:
        candidates = [
            Candidate(index, "GSO", f"source-{index}", "train", 2, "s3://fixture", None)
            for index in range(1, 6)
        ]
        pipeline = TaskPipeline.__new__(TaskPipeline)
        pipeline.candidates = lambda: candidates
        pipeline.num_samples = 3
        pipeline.sample_indices = set()
        self.assertEqual(
            [item.ordinal for item in pipeline._selected_candidates()],
            [1, 2, 3],
        )
        pipeline.num_samples = None
        pipeline.sample_indices = {2, 5}
        self.assertEqual(
            [item.ordinal for item in pipeline._selected_candidates()],
            [2, 5],
        )

    def test_resume_accepts_only_complete_exact_commit_sample(self) -> None:
        metadata = valid_metadata()

        class Body:
            def read(self) -> bytes:
                return json.dumps(metadata).encode("utf-8")

        class CompleteS3:
            def list_objects_v2(self, **kwargs):
                prefix = kwargs["Prefix"]
                return {
                    "Contents": [
                        {"Key": f"{prefix}{name}", "Size": 1}
                        for name in (
                            "input_video.mp4",
                            "target_video.mp4",
                            "prompt.txt",
                            "metadata.json",
                        )
                    ]
                }

            def get_object(self, **_kwargs):
                return {"Body": Body()}

        self.assertTrue(
            sample_exists(
                metadata["sample_id"],
                "s3://fixture/validation/run",
                s3_client=CompleteS3(),
                expected_commit=COMMIT,
            )
        )
        with self.assertRaisesRegex(ValueError, "expected generation commit"):
            sample_exists(
                metadata["sample_id"],
                "s3://fixture/validation/run",
                s3_client=CompleteS3(),
                expected_commit="3" * 40,
            )

    def test_publish_refuses_any_existing_sample_prefix(self) -> None:
        class ExistingS3:
            uploads = []

            def list_objects_v2(self, **_kwargs):
                return {"KeyCount": 1}

            def upload_file(self, *args):
                self.uploads.append(args)

        client = ExistingS3()
        with tempfile.TemporaryDirectory() as temporary, mock.patch(
            "core.base.validate_sample"
        ):
            sample_dir = Path(temporary) / "Task_13_novel_view_generation_000000001"
            sample_dir.mkdir()
            with self.assertRaises(FileExistsError):
                publish_sample(
                    sample_dir,
                    "s3://fixture/validation/run",
                    s3_client=client,
                    expected_commit=COMMIT,
                )
        self.assertEqual(client.uploads, [])


if __name__ == "__main__":
    unittest.main()
