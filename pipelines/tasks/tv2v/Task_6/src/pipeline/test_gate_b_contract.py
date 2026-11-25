#!/usr/bin/env python3
"""Focused synthetic checks for Workflow 3.5 Task_6 Gate B."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK_ROOT))

try:
    from . import pipeline as task_pipeline
    from . import refined_raw
    from . import render_task6 as rt
except ImportError:
    from src.pipeline import pipeline as task_pipeline
    from src.pipeline import refined_raw
    from src.pipeline import render_task6 as rt

from core import TaskSample, compute_sample_fingerprint, video_metadata, write_sample


class GateBContractTests(unittest.TestCase):
    def test_palette_lut_is_exactly_equal_to_reference_distance(self):
        random = np.random.default_rng(6)
        frame = random.integers(0, 256, size=(48, 96, 3), dtype=np.uint8)
        for source_key in rt.CONTRACT_SOURCES:
            rt._PALETTE_CLASS_LUTS.pop(source_key, None)
            palette = rt.declared_rgb(source_key)[:, ::-1].astype(np.float32)
            pixels = frame.astype(np.float32)
            reference = np.argmin(
                np.sum((pixels[:, :, None, :] - palette[None, None, :, :]) ** 2, axis=3),
                axis=2,
            )
            self.assertTrue(np.array_equal(
                rt.nearest_palette_class_map(frame, source_key), reference
            ), source_key)

    def test_archive_member_names_cache_is_shared_without_extracted_files(self):
        shared = {"archive.tar.gz": ("rgb.png", "label.png")}
        first = refined_raw.ArchiveReader({}, names_cache=shared)
        second = refined_raw.ArchiveReader({}, names_cache=shared)
        try:
            self.assertIs(first._names, shared)
            self.assertIs(second._names, shared)
            self.assertEqual(second.names("archive.tar.gz"), shared["archive.tar.gz"])
            self.assertEqual(first._extracted, {})
            self.assertEqual(second._extracted, {})
        finally:
            first.close()
            second.close()

    def test_publication_accepts_only_exact_generation_run_gate_b_prefix(self):
        run_id = "a" * 64
        expected = (
            "s3://__OMNI_TV2V_BUCKET__/validation/"
            f"Task_6_autonomous_driving_object_recognition/runs/{run_id}/gate-b"
        )
        self.assertEqual(
            task_pipeline.validation_publish_uri(expected + "/", expected_run_id=run_id),
            expected,
        )
        rejected = (
            "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_6_autonomous_driving_object_recognition",
            f"s3://__OMNI_TV2V_BUCKET__/validation/Task_6_autonomous_driving_object_recognition/pr-261/{'b' * 40}/gate-b",
            "s3://__OMNI_TV2V_BUCKET__/validation/Task_6_autonomous_driving_object_recognition/runs/short/gate-b",
        )
        for uri in rejected:
            with self.subTest(uri=uri), self.assertRaises(ValueError):
                task_pipeline.validation_publish_uri(uri)
        with self.assertRaisesRegex(ValueError, "does not match"):
            task_pipeline.validation_publish_uri(expected, expected_run_id="b" * 64)

    def test_index_expansion_preserves_group_order_and_partial_tail(self):
        payload = {
            "clip_frames": 128,
            "groups": [
                {
                    "dataset": "synthia_seqs",
                    "source_id": "sequence-a",
                    "archive_keys": ["a.rar"],
                    "frame_count": 129,
                },
                {
                    "dataset": "laia",
                    "source_id": "D001_Town01_R01",
                    "archive_keys": ["rgb.tar.gz", "ss.tar.gz"],
                    "frame_count": 5,
                },
            ],
        }
        clips = refined_raw.indexed_clips(payload)
        self.assertEqual(
            [(clip.dataset_key, clip.frame_start, clip.frame_count) for clip in clips],
            [
                ("synthia_seqs", 0, 128),
                ("synthia_seqs", 128, 1),
                ("laia", 0, 5),
            ],
        )

    def test_publication_requires_matching_explicit_run_id(self):
        run_id = "c" * 64
        uri = (
            "s3://__OMNI_TV2V_BUCKET__/validation/"
            f"Task_6_autonomous_driving_object_recognition/runs/{run_id}/gate-b"
        )
        with self.assertRaisesRegex(ValueError, "generation-run-id"):
            task_pipeline.TaskPipeline(
                {"publish_s3_uri": uri},
                s3_client=object(),
            )

    def test_canonical_final_requires_exact_merged_commit(self):
        final = (
            "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
            "Task_6_autonomous_driving_object_recognition"
        )
        with self.assertRaisesRegex(ValueError, "full-generation-commit"):
            task_pipeline.publication_uri(
                final,
                expected_run_id="d" * 64,
                current_commit="e" * 40,
            )
        with self.assertRaisesRegex(ValueError, "declared merged commit"):
            task_pipeline.publication_uri(
                final,
                expected_run_id="d" * 64,
                current_commit="e" * 40,
                full_generation_commit="f" * 40,
            )
        completed = mock.Mock(stdout=f"{'e' * 40} {'a' * 40} {'b' * 40}\n")
        with mock.patch.object(task_pipeline.subprocess, "run", return_value=completed):
            self.assertEqual(
                task_pipeline.publication_uri(
                    final + "/",
                    expected_run_id="d" * 64,
                    current_commit="e" * 40,
                    full_generation_commit="e" * 40,
                ),
                final,
            )
        completed.stdout = f"{'e' * 40} {'a' * 40}\n"
        with mock.patch.object(task_pipeline.subprocess, "run", return_value=completed):
            with self.assertRaisesRegex(ValueError, "merged Gate B commit"):
                task_pipeline.publication_uri(
                    final,
                    expected_run_id="d" * 64,
                    current_commit="e" * 40,
                    full_generation_commit="e" * 40,
                )

    def test_cache_eviction_removes_only_files_downloaded_by_this_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            downloaded = root / "datasets" / "downloaded.zip"
            retained = root / "datasets" / "retained.zip"
            downloaded.parent.mkdir()
            downloaded.write_bytes(b"downloaded")
            retained.write_bytes(b"retained")
            instance = object.__new__(task_pipeline.TaskPipeline)
            instance.raw_root = root
            instance._downloaded_archives = {downloaded}
            instance._evict_downloaded_archives({"downloaded.zip", "retained.zip"})
            self.assertFalse(downloaded.exists())
            self.assertTrue(retained.exists())

    def test_candidate_optional_binds_archive_window_and_contract(self):
        candidate = task_pipeline.Candidate(
            "kitti_step", "KITTI-STEP", "train", "train/0000:000000",
            ("rgb.zip", "labels.tar.gz"), 0, 128,
        )
        optional = task_pipeline.candidate_optional(candidate)
        self.assertEqual(optional["source_window"]["archive_keys"],
                         ["rgb.zip", "labels.tar.gz"])
        self.assertEqual(optional["source_window"]["num_frames"], 128)
        self.assertEqual(optional["task_contract"]["source_key"], "kitti_step")
        self.assertEqual(optional["task_contract"]["version"],
                         rt.TASK_CONTRACT["schema_version"])

    def test_global_index_selection_never_renumbers_candidates(self):
        candidates = [
            task_pipeline.Candidate(
                "laia", "LAIA", "D001", f"D001_Town01_R01:{start:06d}",
                ("rgb.tar.gz", "ss.tar.gz"), start, 128,
            )
            for start in (0, 128)
        ]
        original = task_pipeline.discover_candidates
        task_pipeline.discover_candidates = lambda: candidates
        try:
            selected = task_pipeline.TaskPipeline(
                {"raw_s3_uri": "s3://__OMNI_TV2V_BUCKET__/raw", "sample_indices": [2]},
                s3_client=object(),
            ).candidates()
            self.assertEqual([(index, item.frame_start) for index, item in selected],
                             [(2, 128)])
            with self.assertRaisesRegex(ValueError, "not found"):
                task_pipeline.TaskPipeline(
                    {"raw_s3_uri": "s3://__OMNI_TV2V_BUCKET__/raw", "sample_indices": [3]},
                    s3_client=object(),
                ).candidates()
        finally:
            task_pipeline.discover_candidates = original

    def test_contiguous_full_shards_are_complete_disjoint_and_balanced(self):
        candidates = [
            task_pipeline.Candidate(
                "laia", "LAIA", "D001", f"candidate-{index:05d}",
                ("rgb.tar.gz", "ss.tar.gz"), index, 1,
            )
            for index in range(11_445)
        ]
        original = task_pipeline.discover_candidates
        task_pipeline.discover_candidates = lambda: candidates
        try:
            shards = [
                task_pipeline.TaskPipeline(
                    {
                        "raw_s3_uri": "s3://__OMNI_TV2V_BUCKET__/raw",
                        "shard_count": 16,
                        "shard_index": shard_index,
                    },
                    s3_client=object(),
                ).candidates()
                for shard_index in range(16)
            ]
        finally:
            task_pipeline.discover_candidates = original

        index_sets = [{index for index, _ in shard} for shard in shards]
        self.assertEqual(set().union(*index_sets), set(range(1, 11_446)))
        self.assertEqual(sum(len(indices) for indices in index_sets), 11_445)
        self.assertLessEqual(max(map(len, shards)) - min(map(len, shards)), 1)
        for left in range(16):
            for right in range(left + 1, 16):
                self.assertTrue(index_sets[left].isdisjoint(index_sets[right]))
        for shard in shards:
            indices = [index for index, _ in shard]
            self.assertEqual(indices, list(range(indices[0], indices[-1] + 1)))

    def test_invalid_or_mixed_full_shards_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "shard_index"):
            task_pipeline.TaskPipeline(
                {"raw_s3_uri": "s3://__OMNI_TV2V_BUCKET__/raw", "shard_count": 16,
                 "shard_index": 16},
                s3_client=object(),
            )
        with self.assertRaisesRegex(ValueError, "sample selection"):
            task_pipeline.TaskPipeline(
                {"raw_s3_uri": "s3://__OMNI_TV2V_BUCKET__/raw", "num_samples": 5,
                 "shard_count": 16, "shard_index": 0},
                s3_client=object(),
            )

    def _write_bound_sample(self, root: Path) -> Path:
        source_key = "kitti_step"
        commit = task_pipeline.repository_head_sha()
        input_frame = np.full((48, 96, 3), 127, dtype=np.uint8)
        car = next(entry["rgb"] for entry in rt.task_palette_classes(source_key)
                   if entry["class"] == "car")
        target = np.zeros((48, 96, 3), dtype=np.uint8)
        target[:, 48:] = car[::-1]
        input_path, target_path = root / "input.mp4", root / "target.mp4"
        self.assertTrue(rt.write_mp4([input_frame] * 4, str(input_path)))
        frames = [target.copy()] * 4
        self.assertTrue(rt.write_mp4(
            frames, str(target_path), crf=rt.TARGET_ENCODING["crf"]
        ))
        candidate = task_pipeline.Candidate(
            source_key, "KITTI-STEP", "train", "train/0000:000000",
            ("rgb.zip", "labels.tar.gz"), 0, 4,
        )
        sample_id = "Task_6_autonomous_driving_object_recognition_000000001"
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample_id,
            "task": {"id": "Task_6", "name": "autonomous_driving_object_recognition",
                     "modality": "v2v"},
            "source": {"dataset": "KITTI-STEP", "split": "train",
                       "sample_id": candidate.source_id,
                       "uri": "s3://__OMNI_TV2V_BUCKET__/raw/example.zip"},
            "media": {
                "input": {"file": "input_video.mp4", **video_metadata(input_path)},
                "target": {"file": "target_video.mp4", **video_metadata(target_path)},
            },
            "pipeline": {"name": "autonomous_driving_object_recognition",
                         "version": task_pipeline.defaults.PIPELINE_VERSION,
                         "commit": commit},
            "optional": task_pipeline.candidate_optional(
                candidate, round_trip_audit=rt.target_round_trip_audit(
                    frames, target_path, source_key
                ),
            ),
        }
        metadata["identity"] = {"sample_fingerprint": compute_sample_fingerprint(metadata)}
        return write_sample(
            TaskSample(sample_id, rt.build_prompt(source_key),
                       input_path, target_path, metadata),
            root / "samples",
        )

    def test_sample_validation_binds_prompt_media_and_metadata(self):
        with tempfile.TemporaryDirectory(prefix="task6-gate-b-test-") as temporary:
            sample = self._write_bound_sample(Path(temporary))
            task_pipeline.validate_task_sample(
                sample, expected_commit=task_pipeline.repository_head_sha()
            )
            (sample / "prompt.txt").write_text("wrong prompt\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prompt"):
                task_pipeline.validate_task_sample(sample)

    def test_contract_resolves_all_refined_sources(self):
        self.assertEqual(set(rt.CONTRACT_SOURCES), set(refined_raw.DATASET_NAMES))
        for source_key, source in rt.CONTRACT_SOURCES.items():
            names = {entry["class"]
                     for entry in rt.PALETTES[source["palette_key"]]["classes"]}
            self.assertFalse(set(source["retained_classes"]) - names, source_key)


if __name__ == "__main__":
    unittest.main()
