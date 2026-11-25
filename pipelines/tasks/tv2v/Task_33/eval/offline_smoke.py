from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import (
    TaskSample,
    compute_sample_fingerprint,
    sample_fingerprint,
    write_sample,
)
from src.pipeline.vector import (
    GenerateOptions,
    _permutation,
    _write_jsonl,
    build_archive_index,
    build_candidates,
    generate_dataset,
    read_candidate_manifest,
    verify_dataset,
)

TEST_COMMIT = "0123456789abcdef0123456789abcdef01234567"


class VectorPipelineTest(unittest.TestCase):
    def test_duplicate_source_rows_receive_distinct_non_identity_permutations(self) -> None:
        orders = {
            tuple(
                _permutation(
                    f"duplicate-row-{occurrence_index}",
                    4,
                    source_combination_occurrence_index_zero_based=occurrence_index,
                    source_combination_total_annotation_rows=5,
                )
            )
            for occurrence_index in range(5)
        }
        self.assertEqual(len(orders), 5)
        self.assertNotIn((0, 1, 2, 3), orders)

    def _video(self, path: Path, color: str) -> None:
        completed = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s=96x64:r=8:d=0.5",
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_manifest_rejections_and_end_to_end_reordering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="task33-test-") as temporary:
            root = Path(temporary)
            annotations = root / "annotations" / "task1"
            annotations.mkdir(parents=True)
            videos = ["a.mp4", "b.mp4", "c.mp4", "d.mp4"]
            actions = ["running", "swimming", "running", "swimming"]
            (root / "class_map.json").write_text(json.dumps(dict(zip(videos, actions))), encoding="utf-8")
            records = [
                {"combination_id": "repeat-is-supported", "class_order": actions, "videos": videos},
                {"combination_id": "bad-map", "class_order": ["running", "dancing", "running", "swimming"], "videos": videos},
            ]
            (annotations / "ordering.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            candidates, rejected = build_candidates(root / "annotations", root / "class_map.json")
            self.assertEqual(len(candidates), 1)
            self.assertEqual({row["reason"] for row in rejected}, {"action_class_map_mismatch"})
            manifest = root / "manifest.jsonl"
            _write_jsonl(manifest, candidates)
            self.assertEqual(read_candidate_manifest(manifest), candidates)

            tampered = json.loads(json.dumps(candidates))
            tampered[0]["sample_name"] = "Task_33_vector_narrative_reordering_999999999"
            tampered_manifest = root / "tampered-manifest.jsonl"
            _write_jsonl(tampered_manifest, tampered)
            with self.assertRaisesRegex(Exception, "sample_name"):
                read_candidate_manifest(tampered_manifest)

            staged = root / "staged"
            staged.mkdir()
            source_videos = []
            for name, color in zip(videos, ("red", "green", "blue", "yellow")):
                path = staged / name
                self._video(path, color)
                source_videos.append(path)
            archives = root / "archives"
            archives.mkdir()
            archive = archives / "k700_val_001.tar.gz"
            with tarfile.open(archive, "w:gz") as handle:
                for source in source_videos:
                    handle.add(source, arcname=f"nested/{source.name}")
            index_path = root / "archive-index.jsonl"
            _write_jsonl(index_path, build_archive_index(archives))

            output = root / "output"
            summary = generate_dataset(
                manifest,
                index_path,
                GenerateOptions(
                    archives_root=archives,
                    output_root=output,
                    pipeline_commit=TEST_COMMIT,
                    output_fps=8,
                    output_size=64,
                    num_samples=1,
                    rejections_path=root / "generation-rejections.jsonl",
                ),
            )
            self.assertEqual(
                summary["written"],
                1,
                (root / "generation-rejections.jsonl").read_text(encoding="utf-8"),
            )
            dataset = output / "Task_33_vector_narrative_reordering"
            self.assertEqual(
                verify_dataset(dataset, expected_commit=TEST_COMMIT)["samples_verified"],
                1,
            )
            sample = next(dataset.iterdir())
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["schema_version"], "1.2")
            self.assertEqual(metadata["sample_id"], sample.name)
            self.assertEqual(metadata["pipeline"]["commit"], TEST_COMMIT)
            sequence = metadata["optional"]["sequence"]
            input_order = sequence["input_order_source_indices_zero_based"]
            target_order = sequence["target_order_source_indices_zero_based"]
            self.assertNotEqual(input_order, [0, 1, 2, 3])
            queues = {action: [] for action in actions}
            for source_index in input_order:
                queues[actions[source_index]].append(source_index)
            expected_target = []
            for action in actions:
                expected_target.append(queues[action].pop(0))
            self.assertEqual(target_order, expected_target)
            self.assertEqual(
                sequence["target_order_input_positions_one_based"],
                [input_order.index(source_index) + 1 for source_index in target_order],
            )
            self.assertEqual(len(metadata["identity"]["sample_fingerprint"]), 64)
            prompt = (sample / "prompt.txt").read_text(encoding="utf-8")
            self.assertTrue(all(action in prompt for action in actions))
            self.assertIn("If an action appears more than once, keep those clips in the same relative order", prompt)
            self.assertEqual({path.name for path in sample.iterdir()}, {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"})
            self.assertEqual(len(sequence["decoded_source_segments"]), 4)
            self.assertEqual(
                [item["source_index_zero_based"] for item in sequence["decoded_source_segments"]],
                [0, 1, 2, 3],
            )

            # Publication is atomic and fail-closed. A copy interruption may
            # not expose a partial sample directory or leave a reusable lock.
            interrupted_metadata = json.loads(json.dumps(metadata))
            interrupted_name = "Task_33_vector_narrative_reordering_000000001"
            interrupted_metadata["sample_id"] = interrupted_name
            interrupted_output = dataset / interrupted_name
            real_copy = shutil.copy2
            copy_calls = 0

            def interrupted_copy(source: Path, destination: Path) -> Path:
                nonlocal copy_calls
                copy_calls += 1
                if copy_calls == 2:
                    raise OSError("simulated interrupted publish")
                return real_copy(source, destination)

            with (
                mock.patch("core.base.shutil.copy2", side_effect=interrupted_copy),
                self.assertRaisesRegex(OSError, "simulated interrupted publish"),
            ):
                write_sample(
                    TaskSample(
                        "Task_33",
                        prompt,
                        sample / "input_video.mp4",
                        sample / "target_video.mp4",
                        interrupted_metadata,
                    ),
                    interrupted_output,
                )
            self.assertFalse(interrupted_output.exists())
            self.assertFalse(any(dataset.glob(f".{interrupted_name}.*")))
            self.assertFalse(any(dataset.glob(f".{interrupted_name}-staging-*")))

            # The first-N contract is deterministic: a valid prior sample is
            # skipped, not replaced or advanced to a later candidate.
            repeat = generate_dataset(
                manifest,
                index_path,
                GenerateOptions(
                    archives_root=archives,
                    output_root=output,
                    pipeline_commit=TEST_COMMIT,
                    output_fps=8,
                    output_size=64,
                    num_samples=1,
                ),
            )
            self.assertEqual((repeat["written"], repeat["skipped"], repeat["rejected"]), (0, 1, 0))

            with self.assertRaisesRegex(Exception, "pipeline.commit"):
                verify_dataset(dataset, expected_commit="f" * 40)

            # The relationship verifier must decode the finished media. A
            # metadata-preserving replacement of Input with Target is not a
            # valid reorder even though the four-file/media contracts remain.
            shutil.copy2(sample / "target_video.mp4", sample / "input_video.mp4")
            with self.assertRaisesRegex(Exception, "decoded Input segment identities/order"):
                verify_dataset(dataset, expected_commit=TEST_COMMIT)
            invalid_bytes = (sample / "input_video.mp4").read_bytes()
            invalid_repeat = generate_dataset(
                manifest,
                index_path,
                GenerateOptions(
                    archives_root=archives,
                    output_root=output,
                    pipeline_commit=TEST_COMMIT,
                    output_fps=8,
                    output_size=64,
                    num_samples=1,
                ),
            )
            self.assertEqual(
                (invalid_repeat["written"], invalid_repeat["skipped"], invalid_repeat["rejected"]),
                (0, 0, 1),
            )
            self.assertEqual((sample / "input_video.mp4").read_bytes(), invalid_bytes)
            self.assertFalse((output / "archive").exists())

            task = dict(metadata["task"])
            source = dict(metadata["source"])
            optional = dict(metadata["optional"])
            fingerprint = metadata["identity"]["sample_fingerprint"]
            self.assertEqual(fingerprint, sample_fingerprint(dict(reversed(task.items())), dict(reversed(source.items())), dict(reversed(optional.items()))))
            changed_source = dict(source)
            changed_source["sample_id"] = "different-candidate"
            self.assertNotEqual(fingerprint, sample_fingerprint(task, changed_source, optional))
            changed_provenance = json.loads(json.dumps(metadata))
            changed_provenance["pipeline"]["version"] = "different-version"
            changed_provenance["pipeline"]["commit"] = "f" * 40
            self.assertEqual(fingerprint, compute_sample_fingerprint(changed_provenance))


if __name__ == "__main__":
    unittest.main()
