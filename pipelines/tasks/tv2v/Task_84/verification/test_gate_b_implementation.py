#!/usr/bin/env python3
"""Regression tests for the Gate B implementation requirements."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import pipeline as subject  # noqa: E402


class FakeS3:
    def __init__(self, archives: dict[str, Path]):
        self.archives = archives
        self.downloaded: list[str] = []

    def download_file(self, _bucket: str, key: str, destination: str) -> None:
        archive_name = Path(key).name
        self.downloaded.append(archive_name)
        shutil.copyfile(self.archives[archive_name], destination)


def make_archive(path: Path, scene: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{scene}/dir_0_mip2.jpg", b"fixture")


class PublicationStageTests(unittest.TestCase):
    def test_local_is_default_and_never_publishes(self) -> None:
        pipeline = subject.TaskPipeline({"raw_root": "/tmp/unused"}, s3_client=FakeS3({}))
        self.assertEqual(pipeline.stage, "local")
        self.assertIsNone(pipeline.publish_uri)

    def test_validation_is_exact_head_bound(self) -> None:
        with self.assertRaisesRegex(ValueError, "exact 40-character"):
            subject.TaskPipeline(
                {"stage": "validation", "pr_number": 69, "head_sha": "short"},
                s3_client=FakeS3({}),
            )
        head = "a" * 40
        run_id = "b" * 64
        with mock.patch.object(subject.TaskPipeline, "_producing_commit", return_value=head):
            pipeline = subject.TaskPipeline(
                {
                    "stage": "validation",
                    "head_sha": head,
                    "generation_run_id": run_id,
                    "repository_root": TASK_ROOT,
                },
                s3_client=FakeS3({}),
            )
        self.assertEqual(
            pipeline.publish_uri,
            "s3://__OMNI_TV2V_BUCKET__/validation/Task_84_shadow_consistency_moving_light/"
            f"runs/{run_id}/gate-b",
        )

    def test_final_requires_exact_merged_commit(self) -> None:
        with self.assertRaisesRegex(ValueError, "merged Gate-B commit"):
            subject.TaskPipeline({"stage": "final"}, s3_client=FakeS3({}))

    def test_final_uses_exact_canonical_prefix_without_run_id(self) -> None:
        merge_commit = "c" * 40
        run_id = "d" * 64
        with mock.patch.object(
            subject.TaskPipeline, "_producing_commit", return_value=merge_commit
        ):
            pipeline = subject.TaskPipeline(
                {
                    "stage": "final",
                    "approved_merge_commit": merge_commit,
                    "generation_run_id": run_id,
                    "repository_root": TASK_ROOT,
                },
                s3_client=FakeS3({}),
            )
        self.assertEqual(
            pipeline.publish_uri,
            "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
            "Task_84_shadow_consistency_moving_light",
        )
        self.assertNotIn(run_id, pipeline.publish_uri)


class SplitExtractionTests(unittest.TestCase):
    def test_root_level_zip_scenes_remain_isolated_by_split(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task84-split-test-") as temporary:
            root = Path(temporary)
            test_archive = root / "fixture-test.zip"
            train_archive = root / "fixture-train.zip"
            make_archive(test_archive, "test_only_scene")
            make_archive(train_archive, "train_only_scene")
            s3 = FakeS3({"test_jpg.zip": test_archive, "train_jpg.zip": train_archive})
            pipeline = subject.TaskPipeline(
                {"raw_root": root / "raw", "split": "all"},
                s3_client=s3,
            )

            self.assertEqual(
                [candidate.source_id for candidate in pipeline.candidates()],
                ["test/test_only_scene", "train/train_only_scene"],
            )
            self.assertEqual(s3.downloaded, ["test_jpg.zip", "train_jpg.zip"])


class TargetVariationTests(unittest.TestCase):
    @mock.patch.object(subject, "video_metadata")
    @mock.patch.object(subject, "validate_sample")
    @mock.patch.object(subject, "_decoded_frames")
    def test_static_target_fails_even_when_it_differs_from_input(
            self, decoded_frames, _validate_sample, video_metadata) -> None:
        video_metadata.return_value = {
            "width": 2, "height": 2, "fps": 8.0, "num_frames": 25,
        }
        static_input = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(25)]
        static_target = [np.ones((2, 2, 3), dtype=np.uint8) for _ in range(25)]
        decoded_frames.side_effect = [static_input, static_target]

        with self.assertRaisesRegex(ValueError, "changing illumination"):
            subject.validate_task_sample(Path("/unused"))

    @mock.patch.object(subject, "video_metadata")
    @mock.patch.object(subject, "validate_sample")
    @mock.patch.object(subject, "_decoded_frames")
    def test_target_internal_change_passes(
            self, decoded_frames, _validate_sample, video_metadata) -> None:
        video_metadata.return_value = {
            "width": 2, "height": 2, "fps": 8.0, "num_frames": 25,
        }
        static_input = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(25)]
        changing_target = [np.ones((2, 2, 3), dtype=np.uint8) for _ in range(25)]
        changing_target[-1] = np.full((2, 2, 3), 2, dtype=np.uint8)
        decoded_frames.side_effect = [static_input, changing_target]

        subject.validate_task_sample(Path("/unused"))


if __name__ == "__main__":
    unittest.main()
