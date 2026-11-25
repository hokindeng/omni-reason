"""Offline end-to-end test for the exact Task_19 transition split."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import validate_sample
from src.pipeline.oops import _video_identity, parse_manifest


class Task19OopsPipelineTest(unittest.TestCase):
    @staticmethod
    def _make_hard_cut_fixture(destination: Path) -> None:
        """Create an eight-second source with a guaranteed black-to-white hard cut at 4s."""
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:size=320x240:rate=10:duration=4",
                "-f", "lavfi", "-i", "color=c=white:size=320x240:rate=10:duration=4",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(destination),
            ],
            check=True,
        )

    @staticmethod
    def _make_continuous_fixture(destination: Path) -> None:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10", "-t", "8", "-an",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(destination),
            ],
            check=True,
        )

    def test_official_transition_times_uses_median_valid_worker_seconds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-manifest-") as temporary_directory:
            temporary = Path(temporary_directory)
            manifest = temporary / "transition_times.json"
            manifest.write_text(
                json.dumps(
                    {
                        "clip_a": {
                            "t": [-1.0, 3.5, 4.5],
                            "len": 8.0,
                            "rel_t": [-0.125, 0.4375, 0.5625],
                        },
                        "clip_b": {"t": [-1.0, -1.0, -1.0], "len": 5.0, "rel_t": [-0.2, -0.2, -0.2]},
                        # heldout_transition_times.json has the same `t` field
                        # but no per-video `len` field.
                        "clip_c": {"t": [1.25], "stdev": 0.0, "n_notfound": 0},
                    }
                ),
                encoding="utf-8",
            )
            (temporary / "train.txt").write_text("clip_a\n", encoding="utf-8")
            parsed = parse_manifest(manifest)
            self.assertEqual(len(parsed), 3)
            self.assertEqual(parsed[0].video_id, "clip_a")
            self.assertEqual(parsed[0].source_split, "train")
            self.assertEqual(parsed[0].transition_values, (3.5, 4.5))
            self.assertEqual(parsed[0].transition_unit_hint, "seconds")
            self.assertIsNone(parsed[0].event_id)
            self.assertIsNone(parsed[0].event_start_seconds)
            self.assertIsNone(parsed[0].event_end_seconds)
            self.assertEqual(parsed[1].transition_values, (-1.0,))
            self.assertEqual(parsed[2].transition_values, (1.25,))

    def test_unannotated_hard_cut_partition_is_not_emitted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-unannotated-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "videos"
            video_root.mkdir(parents=True)
            source_video = video_root / "fixture.mp4"
            self._make_hard_cut_fixture(source_video)
            manifest = raw_root / "unbounded.json"
            manifest.write_text(
                json.dumps(
                    [{"video_path": "videos/fixture.mp4", "transition_seconds": [2.0, 2.2]}]
                ),
                encoding="utf-8",
            )
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--output-root", str(temporary / "output"), "--min-segment-seconds", "0.5",
                    "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 0, generation.stderr + generation.stdout)
            dataset_root = temporary / "output" / "Task_19_oops_reverse_video"
            sample_dirs = sorted(path for path in dataset_root.iterdir() if path.is_dir())
            self.assertEqual(len(sample_dirs), 1)
            metadata = json.loads((sample_dirs[0] / "metadata.json").read_text(encoding="utf-8"))
            optional = metadata["optional"]
            self.assertEqual(optional["event"]["window_provenance"], "annotation_scene_partition")
            self.assertEqual(optional["event"]["end_boundary_kind"], "scene_cut")
            self.assertAlmostEqual(optional["event"]["source_start_seconds"], 0.0, places=3)
            self.assertAlmostEqual(optional["event"]["source_end_seconds"], 4.0, places=2)
            self.assertAlmostEqual(optional["transition"]["time_seconds"], 2.1, places=3)
            self.assertEqual(optional["transition"]["annotation_values"], [2.0, 2.2])

    def test_two_annotated_hard_cut_events_from_one_source_are_separated(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-test-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "videos"
            video_root.mkdir(parents=True)
            source_video = video_root / "fixture.mp4"
            self._make_hard_cut_fixture(source_video)
            manifest = raw_root / "annotations.json"
            manifest.write_text(
                json.dumps([
                    {
                        "video_id": "fixture",
                        "video_path": "videos/fixture.mp4",
                        "transition_seconds": [2.0, 2.2, 6.0],
                        "split": "smoke",
                    }
                ]),
                encoding="utf-8",
            )
            output_root = temporary / "output"
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--output-root", str(output_root), "--min-segment-seconds", "0.5",
                    "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 0, generation.stderr + generation.stdout)

            dataset_root = output_root / "Task_19_oops_reverse_video"
            sample_dirs = sorted(path for path in dataset_root.iterdir() if path.is_dir())
            self.assertEqual(len(sample_dirs), 2)
            expected = (
                (sample_dirs[0], 0.0, 4.0, 2.1),
                (sample_dirs[1], 4.0, 8.0, 6.0),
            )
            for sample_dir, event_start, event_end, transition in expected:
                validate_sample(sample_dir, exact=True)
                self.assertEqual(
                    {path.name for path in sample_dir.iterdir()},
                    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
                )
                metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
                optional = metadata["optional"]
                self.assertEqual(optional["direction"], "after_to_before")
                self.assertEqual(optional["event"]["window_provenance"], "annotation_scene_partition")
                self.assertAlmostEqual(optional["event"]["source_start_seconds"], event_start, places=3)
                self.assertAlmostEqual(optional["event"]["source_end_seconds"], event_end, places=3)
                self.assertAlmostEqual(optional["transition"]["time_seconds"], transition, places=3)
                self.assertAlmostEqual(optional["target_segment"]["start_seconds"], event_start, places=3)
                self.assertAlmostEqual(optional["target_segment"]["end_seconds"], transition, places=3)
                self.assertAlmostEqual(optional["input_segment"]["start_seconds"], transition, places=3)
                self.assertAlmostEqual(optional["input_segment"]["end_seconds"], event_end, places=2)

            resumed = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--output-root", str(output_root), "--min-segment-seconds", "0.5",
                    "--resume", "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(resumed.returncode, 0, resumed.stderr + resumed.stdout)
            resume_summary = json.loads(resumed.stdout)
            self.assertEqual(resume_summary["written"], 0)
            self.assertEqual(resume_summary["resumed"], 2)

            verification = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "eval" / "verify_dataset.py"),
                    "--dataset-root", str(dataset_root),
                    "--expected-commit",
                    subprocess.check_output(
                        ["git", "-C", str(TASK_ROOT.parents[2]), "rev-parse", "HEAD"],
                        text=True,
                    ).strip(),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(verification.returncode, 0, verification.stderr + verification.stdout)

    def test_distant_annotated_events_in_one_shot_are_split_at_midpoint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-clusters-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "videos"
            video_root.mkdir(parents=True)
            self._make_continuous_fixture(video_root / "fixture.mp4")
            manifest = raw_root / "annotations.json"
            manifest.write_text(
                json.dumps([
                    {"video_path": "videos/fixture.mp4", "transition_seconds": [2.0, 6.0]}
                ]),
                encoding="utf-8",
            )
            output_root = temporary / "output"
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--output-root", str(output_root), "--min-segment-seconds", "0.5",
                    "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 0, generation.stderr + generation.stdout)
            sample_dirs = sorted(
                path for path in (output_root / "Task_19_oops_reverse_video").iterdir()
                if path.is_dir()
            )
            self.assertEqual(len(sample_dirs), 2)
            boundaries = []
            for sample_dir in sample_dirs:
                metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
                validate_sample(sample_dir, exact=True)
                boundaries.append((
                    metadata["optional"]["event"]["source_start_seconds"],
                    metadata["optional"]["event"]["source_end_seconds"],
                    metadata["optional"]["transition"]["time_seconds"],
                ))
            self.assertEqual(boundaries, [(0.0, 4.0, 2.0), (4.0, 8.0, 6.0)])

    def test_official_filtered_native_split_policy_avoids_overlap_duplicates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-official-scope-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "videos"
            video_root.mkdir(parents=True)
            self._make_hard_cut_fixture(video_root / "train_clip.mp4")
            self._make_hard_cut_fixture(video_root / "val_clip.mp4")
            primary_manifest = raw_root / "transition_times.json"
            heldout_manifest = raw_root / "heldout_transition_times.json"
            primary_manifest.write_text(
                json.dumps(
                    {
                        "train_clip": {"t": [2.0, 2.2], "len": 8.0},
                        # The primary val record must not be emitted: heldout
                        # is the canonical annotation source for native val.
                        "val_clip": {"t": [2.5], "len": 8.0},
                        # This record has media available in a real archive but
                        # is outside the official filtered scope.
                        "unfiltered_clip": {"t": [2.0], "len": 8.0},
                    }
                ),
                encoding="utf-8",
            )
            heldout_manifest.write_text(
                json.dumps(
                    {
                        "train_clip": {"t": [6.0]},
                        "val_clip": {"t": [6.0]},
                    }
                ),
                encoding="utf-8",
            )
            (raw_root / "train.txt").write_text(
                "train_clip\nunfiltered_clip\n", encoding="utf-8"
            )
            (raw_root / "val.txt").write_text("val_clip\n", encoding="utf-8")
            (raw_root / "filtered_vids.txt").write_text(
                "train_clip\nval_clip\n", encoding="utf-8"
            )
            person_review_list = raw_root / "2026-07-27_person-content-review.json"
            person_review_list.write_text(
                json.dumps([
                    {
                        "video_id": "train_clip",
                        "person_content_disposition": "retain_internal",
                        "review_version": "synthetic-smoke-v1",
                    },
                    {
                        "video_id": "val_clip",
                        "person_content_disposition": "retain_internal",
                        "review_version": "synthetic-smoke-v1",
                    },
                ]),
                encoding="utf-8",
            )
            output_root = temporary / "output"
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root),
                    "--manifest", str(primary_manifest),
                    "--manifest", str(heldout_manifest),
                    "--output-root", str(output_root),
                    "--person-content-review-list", str(person_review_list),
                    "--min-segment-seconds", "0.5", "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 0, generation.stderr + generation.stdout)
            summary = json.loads(generation.stdout[generation.stdout.index("{"):])
            self.assertEqual(summary["scope_policy"]["name"], "official_filtered_native_split_v1")
            self.assertEqual(summary["records_loaded"], 5)
            self.assertEqual(summary["records_considered"], 2)
            self.assertEqual(summary["scope_policy"]["excluded_unfiltered_records"], 1)
            self.assertEqual(summary["scope_policy"]["excluded_wrong_annotation_source_records"], 2)
            self.assertEqual(summary["person_content_review"]["retained_source_count"], 2)
            self.assertEqual(summary["person_content_review"]["unreviewed_source_count"], 0)
            self.assertEqual(summary["written"], 2)

            dataset_root = output_root / "Task_19_oops_reverse_video"
            sample_dirs = sorted(path for path in dataset_root.iterdir() if path.is_dir())
            self.assertEqual(len(sample_dirs), 2)
            samples = {
                json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))["source"]["sample_id"]:
                json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
                for sample_dir in sample_dirs
            }
            self.assertEqual(set(samples), {"train_clip", "val_clip"})
            self.assertEqual(samples["train_clip"]["source"]["split"], "train")
            self.assertEqual(samples["train_clip"]["optional"]["source_video"]["annotation_source"], "official_primary")
            self.assertEqual(samples["val_clip"]["source"]["split"], "val")
            self.assertEqual(samples["val_clip"]["optional"]["source_video"]["annotation_source"], "official_heldout")
            self.assertEqual(samples["val_clip"]["optional"]["transition"]["worker_confidence"], "single_worker")
            for metadata in samples.values():
                self.assertEqual(
                    list(metadata),
                    [
                        "schema_version", "sample_id", "task", "source", "media",
                        "pipeline", "optional", "identity",
                    ],
                )
                self.assertEqual(metadata["schema_version"], "1.2")
                self.assertRegex(metadata["pipeline"]["commit"], r"^[0-9a-f]{40}$")
                self.assertTrue(metadata["source"]["uri"].startswith("s3://__OMNI_TV2V_BUCKET__/raw/"))
                self.assertEqual(metadata["optional"]["source_video"]["scope_policy"], "official_filtered_native_split_v1")
                self.assertEqual(
                    metadata["optional"]["person_content_review"]["disposition"],
                    "retain_internal",
                )
                self.assertNotIn(str(raw_root.resolve()), json.dumps(metadata))
            for sample_dir in sample_dirs:
                validate_sample(sample_dir, exact=True)

    def test_official_run_without_filtered_list_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-missing-filter-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            raw_root.mkdir()
            manifest = raw_root / "transition_times.json"
            manifest.write_text(
                json.dumps({"train_clip": {"t": [2.0], "len": 8.0}}),
                encoding="utf-8",
            )
            (raw_root / "train.txt").write_text("train_clip\n", encoding="utf-8")
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--output-root", str(temporary / "output"), "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 2)
            self.assertIn("official Oops! scope requires filtered_vids.txt", generation.stderr)

    def test_official_generation_requires_versioned_person_content_review(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-person-content-required-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "videos"
            video_root.mkdir(parents=True)
            self._make_hard_cut_fixture(video_root / "train_clip.mp4")
            manifest = raw_root / "transition_times.json"
            manifest.write_text(
                json.dumps({"train_clip": {"t": [2.0], "len": 8.0}}),
                encoding="utf-8",
            )
            (raw_root / "train.txt").write_text("train_clip\n", encoding="utf-8")
            (raw_root / "filtered_vids.txt").write_text("train_clip\n", encoding="utf-8")
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--output-root", str(temporary / "output"), "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 2)
            self.assertIn("official media generation requires", generation.stderr)

    def test_video_title_periods_do_not_collapse_scope_or_media_identity(self) -> None:
        first_id = "Fails vs. Winter19"
        second_id = "Fails vs. Winter5"
        self.assertNotEqual(_video_identity(first_id), _video_identity(second_id))
        self.assertEqual(_video_identity(f"{first_id}.mp4"), _video_identity(first_id))
        with tempfile.TemporaryDirectory(prefix="task19-oops-title-period-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "oops_video" / "train"
            video_root.mkdir(parents=True)
            self._make_hard_cut_fixture(video_root / f"{first_id}.mp4")
            self._make_hard_cut_fixture(video_root / f"{second_id}.mp4")
            manifest = raw_root / "transition_times.json"
            manifest.write_text(
                json.dumps({
                    first_id: {"t": [2.0], "len": 8.0},
                    second_id: {"t": [2.0], "len": 8.0},
                }),
                encoding="utf-8",
            )
            (raw_root / "train.txt").write_text(
                f"{first_id}\n{second_id}\n", encoding="utf-8"
            )
            (raw_root / "filtered_vids.txt").write_text(
                f"{first_id}\n{second_id}\n", encoding="utf-8"
            )
            person_review_list = raw_root / "2026-07-27_person-content-review.json"
            person_review_list.write_text(
                json.dumps([
                    {
                        "video_id": first_id,
                        "person_content_disposition": "retain_internal",
                        "review_version": "synthetic-smoke-v1",
                    },
                    {
                        "video_id": second_id,
                        "person_content_disposition": "retain_internal",
                        "review_version": "synthetic-smoke-v1",
                    },
                ]),
                encoding="utf-8",
            )
            output_root = temporary / "output"
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--output-root", str(output_root),
                    "--person-content-review-list", str(person_review_list),
                    "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 0, generation.stderr + generation.stdout)
            summary = json.loads(generation.stdout[generation.stdout.index("{"):])
            self.assertEqual(summary["scope_policy"]["deduplicated_official_source_records"], 0)
            self.assertEqual(summary["written"], 2)
            sample_dirs = sorted(
                path for path in (output_root / "Task_19_oops_reverse_video").iterdir()
                if path.is_dir()
            )
            sources = {
                json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
                ["source"]["sample_id"]
                for sample_dir in sample_dirs
            }
            self.assertEqual(sources, {first_id, second_id})

    def test_reviewed_event_window_overrides_automatic_partitioning(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-reviewed-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "videos"
            video_root.mkdir(parents=True)
            self._make_hard_cut_fixture(video_root / "fixture.mp4")
            manifest = raw_root / "reviewed.json"
            manifest.write_text(
                json.dumps([
                    {
                        "video_path": "videos/fixture.mp4",
                        "event_id": "reviewed_fixture_event",
                        "event_start_seconds": 0.0,
                        "event_end_seconds": 4.0,
                        "transition_time": 2.0,
                    }
                ]),
                encoding="utf-8",
            )
            output_root = temporary / "output"
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--output-root", str(output_root), "--min-segment-seconds", "0.5",
                    "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 0, generation.stderr + generation.stdout)
            sample_dirs = sorted(
                path for path in (output_root / "Task_19_oops_reverse_video").iterdir()
                if path.is_dir()
            )
            self.assertEqual(len(sample_dirs), 1)
            metadata = json.loads((sample_dirs[0] / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["optional"]["event"]["event_id"], "reviewed_fixture_event")
            self.assertEqual(metadata["optional"]["event"]["window_provenance"], "reviewed_event_manifest")
            self.assertEqual(metadata["optional"]["event"]["start_boundary_kind"], "reviewed_manifest")
            self.assertEqual(metadata["optional"]["event"]["end_boundary_kind"], "reviewed_manifest")

    def test_reviewed_event_window_replaces_unbounded_source_record(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-reviewed-replace-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "videos"
            video_root.mkdir(parents=True)
            self._make_hard_cut_fixture(video_root / "fixture.mp4")
            automatic_manifest = raw_root / "automatic.json"
            reviewed_manifest = raw_root / "reviewed.json"
            automatic_manifest.write_text(
                json.dumps([{"video_path": "videos/fixture.mp4", "transition_seconds": [2.0]}]),
                encoding="utf-8",
            )
            reviewed_manifest.write_text(
                json.dumps([
                    {
                        "video_path": "videos/fixture.mp4",
                        "event_id": "reviewed_fixture_event",
                        "event_start_seconds": 0.0,
                        "event_end_seconds": 4.0,
                        "transition_seconds": 2.0,
                    }
                ]),
                encoding="utf-8",
            )
            output_root = temporary / "output"
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(automatic_manifest),
                    "--manifest", str(reviewed_manifest), "--output-root", str(output_root),
                    "--min-segment-seconds", "0.5", "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 0, generation.stderr + generation.stdout)
            summary = json.loads(generation.stdout[generation.stdout.index("{"):])
            self.assertEqual(summary["scope_policy"]["overridden_automatic_source_records"], 1)
            sample_dirs = sorted(
                path for path in (output_root / "Task_19_oops_reverse_video").iterdir()
                if path.is_dir()
            )
            self.assertEqual(len(sample_dirs), 1)
            metadata = json.loads((sample_dirs[0] / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["optional"]["event"]["event_id"], "reviewed_fixture_event")
            self.assertEqual(metadata["optional"]["event"]["window_provenance"], "reviewed_event_manifest")

    def test_manual_review_list_defers_continuous_shot_and_writes_queue(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-manual-review-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "videos"
            video_root.mkdir(parents=True)
            self._make_continuous_fixture(video_root / "deferred.mp4")
            self._make_continuous_fixture(video_root / "eligible.mp4")
            manifest = raw_root / "annotations.json"
            manifest.write_text(
                json.dumps([
                    {"video_path": "videos/deferred.mp4", "transition_seconds": [2.0]},
                    {"video_path": "videos/eligible.mp4", "transition_seconds": [2.0]},
                ]),
                encoding="utf-8",
            )
            review_list = raw_root / "2026-07-26_continuous-shot-review.json"
            review_list.write_text(
                json.dumps([
                    {
                        "video_id": "deferred",
                        "review_reason": "continuous_shot_unannotated_incident",
                        "review_observation": "A later unrelated incident has no hard cut or annotation.",
                    }
                ]),
                encoding="utf-8",
            )
            output_root = temporary / "output"
            queue_path = output_root / "2026-07-26_task19-manual-review-queue.json"
            generation = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--manual-review-list", str(review_list),
                    "--manual-review-queue", str(queue_path),
                    "--output-root", str(output_root), "--min-segment-seconds", "0.5",
                    "--fail-fast",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(generation.returncode, 0, generation.stderr + generation.stdout)
            summary = json.loads(generation.stdout[generation.stdout.index("{"):])
            self.assertEqual(summary["records_considered"], 2)
            self.assertEqual(summary["records_eligible_for_generation"], 1)
            self.assertEqual(summary["manual_review"]["deferred_record_count"], 1)
            self.assertEqual(summary["written"], 1)

            queue = json.loads(queue_path.read_text(encoding="utf-8"))
            self.assertEqual(queue["schema_version"], "task19-oops-manual-review-v1")
            self.assertEqual(queue["deferred_source_count"], 1)
            self.assertEqual(len(queue["entries"]), 1)
            self.assertEqual(queue["entries"][0]["status"], "pending_human_review")
            self.assertEqual(queue["entries"][0]["source"]["video_id"], "deferred")
            self.assertEqual(
                queue["entries"][0]["review_flags"][0]["reason"],
                "continuous_shot_unannotated_incident",
            )

            sample_dirs = sorted(
                path for path in (output_root / "Task_19_oops_reverse_video").iterdir()
                if path.is_dir()
            )
            self.assertEqual(len(sample_dirs), 1)
            metadata = json.loads((sample_dirs[0] / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["source"]["sample_id"], "eligible")
            validate_sample(sample_dirs[0], exact=True)

    def test_plan_only_reports_segment_eligibility_without_creating_samples(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task19-oops-plan-only-") as temporary_directory:
            temporary = Path(temporary_directory)
            raw_root = temporary / "raw"
            video_root = raw_root / "videos"
            video_root.mkdir(parents=True)
            self._make_continuous_fixture(video_root / "eligible.mp4")
            self._make_continuous_fixture(video_root / "too_short_before.mp4")
            manifest = raw_root / "annotations.json"
            manifest.write_text(
                json.dumps([
                    {"video_path": "videos/eligible.mp4", "transition_seconds": [2.0]},
                    {"video_path": "videos/too_short_before.mp4", "transition_seconds": [0.5]},
                ]),
                encoding="utf-8",
            )
            output_root = temporary / "output"
            summary_path = temporary / "2026-07-26_task19-plan-summary.json"
            planning = subprocess.run(
                [
                    sys.executable, str(TASK_ROOT / "scripts" / "generate.py"),
                    "--raw-root", str(raw_root), "--manifest", str(manifest),
                    "--output-root", str(output_root), "--summary-path", str(summary_path),
                    "--plan-only",
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(planning.returncode, 0, planning.stderr + planning.stdout)
            summary = json.loads(planning.stdout[planning.stdout.index("{"):])
            self.assertEqual(summary["mode"], "plan_only")
            self.assertEqual(summary["event_candidates"], 2)
            self.assertEqual(summary["segment_eligible"], 1)
            self.assertEqual(summary["segment_rejected"], 1)
            self.assertEqual(summary["planned"], 1)
            self.assertEqual(summary["written"], 0)
            self.assertEqual(summary["eligible_event_breakdown"]["split"], {"unspecified": 1})
            self.assertFalse((output_root / "Task_19_oops_reverse_video").exists())
            self.assertEqual(
                json.loads(summary_path.read_text(encoding="utf-8")), summary
            )


if __name__ == "__main__":
    unittest.main()
