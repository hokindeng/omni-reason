from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.annotations import (  # noqa: E402
    build_candidate_inventory,
    canonical_sha256,
    candidates_from_inventory,
)
from src.pipeline.config import (  # noqa: E402
    DEFAULT_CONFIG,
    EXCLUDED_SOURCE_CANDIDATES,
)
from src.pipeline.pipeline import audit_sample, generate_sample  # noqa: E402
from src.pipeline.video import encode_input, probe_video  # noqa: E402

COMMIT = "a" * 40


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Task365PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="task365-test-")
        self.root = Path(self.temporary.name)
        self.raw = self.root / "raw"
        (self.raw / "labels" / "labels").mkdir(parents=True)
        (self.raw / "videos").mkdir(parents=True)
        labels = {
            "Holding something": "0",
            "Pushing something from right to left": "1",
        }
        train = [
            {
                "id": "20",
                "label": "pushing a strap from right to left",
                "template": "Pushing [something] from right to left",
                "placeholders": ["strap"],
            },
            {
                "id": "3",
                "label": "holding a cup",
                "template": "Holding [something]",
                "placeholders": ["cup"],
            },
        ]
        validation = [
            {
                "id": "11",
                "label": "holding a bottle",
                "template": "Holding [something]",
                "placeholders": ["bottle"],
            }
        ]
        for name, value in (
            ("labels.json", labels),
            ("train.json", train),
            ("validation.json", validation),
        ):
            (self.raw / "labels" / "labels" / name).write_text(
                json.dumps(value), encoding="utf-8"
            )
        for video_id in ("3", "11", "20"):
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=321x241:rate=12:duration=1",
                    "-c:v",
                    "libvpx-vp9",
                    "-an",
                    str(self.raw / "videos" / f"{video_id}.webm"),
                ],
                check=True,
            )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_inventory_order_and_template_mapping(self) -> None:
        inventory = build_candidate_inventory(
            self.raw / "labels" / "labels", enforce_counts=False
        )
        candidates = candidates_from_inventory(inventory)
        self.assertEqual([item.video_id for item in candidates], ["3", "20", "11"])
        self.assertEqual([item.index for item in candidates], [0, 1, 2])
        self.assertEqual([item.source_index for item in candidates], [0, 1, 2])
        self.assertEqual(candidates[1].class_id, 1)
        self.assertEqual(inventory["schema_version"], "task-365-candidate-inventory/2")
        self.assertEqual(inventory["source_candidate_count"], 3)
        self.assertEqual(inventory["excluded_candidate_count"], 0)
        self.assertEqual(inventory["excluded_candidates"], [])
        self.assertEqual(
            inventory["source_split_counts"], {"train": 2, "validation": 1}
        )
        self.assertEqual(inventory["split_counts"], {"train": 2, "validation": 1})

    def test_inventory_exclusion_reindexes_and_preserves_source_identity(self) -> None:
        inventory = build_candidate_inventory(
            self.raw / "labels" / "labels", enforce_counts=False
        )
        excluded = inventory["candidates"].pop(1)
        inventory["candidates"][1]["index"] = 1
        inventory["excluded_candidates"] = [
            {
                "source_index": excluded["source_index"],
                "split": excluded["split"],
                "video_id": excluded["video_id"],
                "class_id": excluded["class_id"],
                "label": excluded["label"],
                "template": excluded["template"],
                "placeholders": excluded["placeholders"],
                "reason": "action-label-exceeds-four-line-card-limit",
            }
        ]
        inventory["candidate_count"] = 2
        inventory["excluded_candidate_count"] = 1
        inventory["split_counts"] = {"train": 1, "validation": 1}
        inventory.pop("inventory_sha256")
        inventory["inventory_sha256"] = canonical_sha256(inventory)

        candidates = candidates_from_inventory(inventory)
        self.assertEqual([item.index for item in candidates], [0, 1])
        self.assertEqual([item.source_index for item in candidates], [0, 2])
        self.assertEqual([item.video_id for item in candidates], ["3", "11"])

        inventory["candidates"][1]["source_index"] = 1
        inventory.pop("inventory_sha256")
        inventory["inventory_sha256"] = canonical_sha256(inventory)
        with self.assertRaisesRegex(ValueError, "source coverage"):
            candidates_from_inventory(inventory)

    def test_frozen_full_exclusion_contract(self) -> None:
        self.assertEqual(DEFAULT_CONFIG.pipeline_version, "0.1.2")
        self.assertEqual(DEFAULT_CONFIG.expected_source_candidates, 193_690)
        self.assertEqual(DEFAULT_CONFIG.expected_full_candidates, 193_686)
        self.assertEqual(DEFAULT_CONFIG.expected_excluded_candidates, 4)
        self.assertEqual(
            [item.source_index for item in EXCLUDED_SOURCE_CANDIDATES],
            [60_435, 88_852, 154_462, 187_866],
        )
        self.assertEqual(
            [item.video_id for item in EXCLUDED_SOURCE_CANDIDATES],
            ["79173", "116301", "201947", "168331"],
        )

    def test_end_to_end_resume_and_determinism(self) -> None:
        inventory = build_candidate_inventory(
            self.raw / "labels" / "labels", enforce_counts=False
        )
        candidate = candidates_from_inventory(inventory)[0]
        first_root = self.root / "first"
        second_root = self.root / "second"
        result = generate_sample(
            candidate,
            raw_root=self.raw,
            output_root=first_root,
            expected_commit=COMMIT,
        )
        self.assertEqual(result["status"], "generated")
        sample = first_root / candidate.sample_id()
        self.assertEqual(sorted(path.name for path in sample.iterdir()), [
            "input_video.mp4",
            "metadata.json",
            "prompt.txt",
            "target_video.mp4",
        ])
        input_probe = probe_video(sample / "input_video.mp4")
        target_probe = probe_video(sample / "target_video.mp4")
        source_probe = probe_video(self.raw / "videos" / f"{candidate.video_id}.webm")
        self.assertEqual(
            (input_probe.width, input_probe.height),
            (
                source_probe.width + source_probe.width % 2,
                source_probe.height + source_probe.height % 2,
            ),
        )
        self.assertEqual(input_probe.num_frames, 12)
        self.assertEqual(input_probe, target_probe)
        self.assertEqual(
            generate_sample(
                candidate,
                raw_root=self.raw,
                output_root=first_root,
                expected_commit=COMMIT,
            )["status"],
            "verified-existing",
        )
        with self.assertRaisesRegex(ValueError, "candidate identity differs"):
            generate_sample(
                replace(candidate, source_index=candidate.source_index + 1),
                raw_root=self.raw,
                output_root=first_root,
                expected_commit=COMMIT,
            )
        generate_sample(
            candidate,
            raw_root=self.raw,
            output_root=second_root,
            expected_commit=COMMIT,
        )
        second = second_root / candidate.sample_id()
        for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
            self.assertEqual(file_sha256(sample / name), file_sha256(second / name))
        self.assertEqual(
            audit_sample(sample, expected_commit=COMMIT)["status"], "valid"
        )

    def test_nominal_12fps_timestamp_gap_is_normalized_without_frame_loss(self) -> None:
        source = self.raw / "videos" / "timestamp-gap.webm"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=427x240:rate=12",
                "-vf",
                "setpts=PTS+gte(N\\,10)/(12*TB)",
                "-frames:v",
                "21",
                "-c:v",
                "libvpx-vp9",
                "-an",
                str(source),
            ],
            check=True,
        )
        source_probe = probe_video(source)
        self.assertAlmostEqual(source_probe.fps, 12.0)
        self.assertEqual(source_probe.num_frames, 21)
        first = self.root / "timestamp-gap-first.mp4"
        second = self.root / "timestamp-gap-second.mp4"
        _, first_probe = encode_input(source, first)
        _, second_probe = encode_input(source, second)
        self.assertEqual(
            (first_probe.width, first_probe.height),
            (
                source_probe.width + source_probe.width % 2,
                source_probe.height + source_probe.height % 2,
            ),
        )
        self.assertAlmostEqual(first_probe.fps, 12.0)
        self.assertEqual(first_probe.num_frames, source_probe.num_frames)
        self.assertAlmostEqual(first_probe.duration_seconds, 21 / 12)
        self.assertEqual(first_probe, second_probe)
        self.assertEqual(file_sha256(first), file_sha256(second))

    def test_unknown_template_fails_closed(self) -> None:
        path = self.raw / "labels" / "labels" / "validation.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload[0]["template"] = "Unknown [something]"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unknown template"):
            build_candidate_inventory(
                self.raw / "labels" / "labels", enforce_counts=False
            )

    def test_formal_generation_binds_video_and_annotations(self) -> None:
        inventory = build_candidate_inventory(
            self.raw / "labels" / "labels", enforce_counts=False
        )
        candidate = candidates_from_inventory(inventory)[0]
        source_path = self.raw / "videos" / f"{candidate.video_id}.webm"
        annotation_rows = []
        for name, digest in sorted(inventory["annotation_sha256"].items()):
            annotation_path = self.raw / "labels" / "labels" / name
            annotation_rows.append(
                {
                    "name": name,
                    "uri": DEFAULT_CONFIG.annotation_uri(name),
                    "version_id": f"version-{name}",
                    "etag": f"etag-{name}",
                    "sha256": digest,
                    "size_bytes": annotation_path.stat().st_size,
                    "server_side_encryption": "AES256",
                    "owner_tag": "task-owner",
                }
            )
        source_inventory = {
            "schema_version": "task-365-source-inventory/1",
            "task": {"id": "Task_365", "name": "clip_action_recognition_overlay"},
            "videos": [
                {
                    "video_id": candidate.video_id,
                    "uri": DEFAULT_CONFIG.source_video_uri(candidate.video_id),
                    "version_id": "version-video",
                    "etag": "etag-video",
                    "sha256": file_sha256(source_path),
                    "size_bytes": source_path.stat().st_size,
                    "server_side_encryption": "AES256",
                    "owner_tag": "task-owner",
                }
            ],
            "annotations": annotation_rows,
        }
        source_inventory["source_inventory_sha256"] = canonical_sha256(source_inventory)
        source_inventory_path = self.root / "source-inventory.json"
        source_inventory_path.write_text(json.dumps(source_inventory), encoding="utf-8")
        result = generate_sample(
            candidate,
            raw_root=self.raw,
            output_root=self.root / "formal",
            expected_commit=COMMIT,
            source_inventory=source_inventory_path,
            annotation_sha256=inventory["annotation_sha256"],
            formal=True,
        )
        self.assertEqual(result["status"], "generated")
        metadata = json.loads(
            (
                self.root
                / "formal"
                / candidate.sample_id()
                / "metadata.json"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            metadata["optional"]["source_video"]["version_id"], "version-video"
        )
        self.assertEqual(metadata["optional"]["candidate_index"], candidate.index)
        self.assertEqual(
            metadata["optional"]["source_candidate_index"], candidate.source_index
        )
        self.assertEqual(
            set(metadata["optional"]["source_annotations"]),
            {"labels.json", "train.json", "validation.json"},
        )


if __name__ == "__main__":
    unittest.main()
