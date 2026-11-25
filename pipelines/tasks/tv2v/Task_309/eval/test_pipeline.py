#!/usr/bin/env python3
"""Deterministic fixture tests for Task 309 parsing, timing, media, and resume."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
import sys

sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_SAMPLE_FILES,
    MAX_CONCURRENT_RELATIONS,
    OFFICIAL_VIDEO_ARCHIVES,
    PROMPT,
    RAW_S3_PREFIX,
    TEXT_SCALE_MULTIPLIER,
    PipelineConfig,
)
from src.pipeline.pipeline import Task309Pipeline  # noqa: E402
from src.pipeline.render import (  # noqa: E402
    FrameRenderer,
    LosslessVideoWriter,
    _LabelPlacer,
    _line_parameters,
    _rectangles_intersect,
    _relation_label_text,
    color_for_tid,
    probe_encoding,
)
from src.pipeline.source import (  # noqa: E402
    VidORSource,
    human_relation_annotation,
    parse_annotation,
)
from src.pipeline.storage import (  # noqa: E402
    download_versioned_raw,
    expected_final_keys,
    publish_file_create_once,
)

PUBLISH_SPEC = importlib.util.spec_from_file_location(
    "task309_publish_validation",
    TASK_ROOT / "scripts" / "publish_validation.py",
)
if PUBLISH_SPEC is None or PUBLISH_SPEC.loader is None:
    raise RuntimeError("Cannot load Task 309 Validation publisher")
PUBLISH_VALIDATION = importlib.util.module_from_spec(PUBLISH_SPEC)
PUBLISH_SPEC.loader.exec_module(PUBLISH_VALIDATION)
FULL_PLAN_SPEC = importlib.util.spec_from_file_location(
    "task309_plan_full",
    TASK_ROOT / "scripts" / "plan_full.py",
)
if FULL_PLAN_SPEC is None or FULL_PLAN_SPEC.loader is None:
    raise RuntimeError("Cannot load Task 309 Full planner")
FULL_PLAN = importlib.util.module_from_spec(FULL_PLAN_SPEC)
FULL_PLAN_SPEC.loader.exec_module(FULL_PLAN)


class Task309FixtureTest(unittest.TestCase):
    def test_full_run_id_uses_exact_workflow_identity(self) -> None:
        arguments = {
            "commit": "a" * 40,
            "task_tree_digest": "b" * 64,
            "dependency_lock_sha256": "c" * 64,
            "raw_source_receipt_sha256": "d" * 64,
            "candidate_inventory_sha256": "e" * 64,
            "candidate_count": 4_802,
            "archive_plans": [
                {
                    "archive_name": "training-video-part1.zip",
                    "sample_count": 500,
                    "archive_sha256": "f" * 64,
                }
            ],
            "final_output_plan_sha256": "1" * 64,
        }
        identity, config = FULL_PLAN.build_generation_identity(**arguments)
        self.assertEqual(
            set(identity),
            {
                "code_commit",
                "task_tree_sha256",
                "dependency_lock_sha256",
                "container_image_digest",
                "source_inventory_sha256",
                "entrypoint",
                "arguments",
                "config_sha256",
                "seed",
                "order",
            },
        )
        self.assertEqual(
            identity["config_sha256"],
            hashlib.sha256(FULL_PLAN.canonical_bytes(config)).hexdigest(),
        )
        run_id = hashlib.sha256(
            FULL_PLAN.canonical_bytes(identity)
        ).hexdigest()
        changed = dict(arguments)
        changed["final_output_plan_sha256"] = "2" * 64
        changed_identity, _ = FULL_PLAN.build_generation_identity(**changed)
        self.assertNotEqual(identity, changed_identity)
        self.assertNotEqual(
            run_id,
            hashlib.sha256(
                FULL_PLAN.canonical_bytes(changed_identity)
            ).hexdigest(),
        )

    def test_validation_run_id_uses_exact_workflow_identity(self) -> None:
        arguments = {
            "producing_commit": "a" * 40,
            "task_tree_digest": "b" * 64,
            "source_inventory_sha256": "c" * 64,
            "candidate_inventory_sha256": "d" * 64,
            "source_audit_sha256": "e" * 64,
            "output_audit_sha256": "f" * 64,
            "reproduction_audit_sha256": "1" * 64,
            "selected_ordinals": [0, 5],
            "selected_sample_ids": [
                "Task_309_video_object_relation_annotation_000000000",
                "Task_309_video_object_relation_annotation_000000005",
            ],
            "video_archive_names": [
                "training-video-part1.zip",
                "validation-video.zip",
            ],
        }
        with patch.object(
            PUBLISH_VALIDATION,
            "git_bytes",
            return_value=b"fixture dependency lock\n",
        ):
            identity, config = PUBLISH_VALIDATION.build_generation_identity(
                **arguments
            )
        self.assertEqual(
            set(identity),
            {
                "code_commit",
                "task_tree_sha256",
                "dependency_lock_sha256",
                "container_image_digest",
                "source_inventory_sha256",
                "entrypoint",
                "arguments",
                "config_sha256",
                "seed",
                "order",
            },
        )
        self.assertEqual(
            identity["config_sha256"],
            hashlib.sha256(
                PUBLISH_VALIDATION.canonical_bytes(config)
            ).hexdigest(),
        )
        run_id = hashlib.sha256(
            PUBLISH_VALIDATION.canonical_bytes(identity)
        ).hexdigest()
        self.assertRegex(run_id, r"^[0-9a-f]{64}$")
        changed = dict(arguments)
        changed["output_audit_sha256"] = "2" * 64
        with patch.object(
            PUBLISH_VALIDATION,
            "git_bytes",
            return_value=b"fixture dependency lock\n",
        ):
            changed_identity, _ = PUBLISH_VALIDATION.build_generation_identity(
                **changed
            )
        self.assertNotEqual(identity, changed_identity)
        self.assertNotEqual(
            run_id,
            hashlib.sha256(
                PUBLISH_VALIDATION.canonical_bytes(changed_identity)
            ).hexdigest(),
        )

    def test_frozen_gate_b_selection_matches_admission_contract(self) -> None:
        selection = json.loads(
            (TASK_ROOT / "eval" / "2026-08-25_gate-b-selection.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(selection["schema"], "task309-gate-b-selection/5")
        self.assertEqual(selection["candidate_count"], 4_802)
        self.assertEqual(selection["excluded_count"], 3_033)
        self.assertEqual(
            selection["annotation_policy"]["human_categories"],
            ["adult", "baby", "child"],
        )
        self.assertEqual(
            selection["maximum_admitted_concurrent_human_relations"],
            MAX_CONCURRENT_RELATIONS,
        )
        self.assertEqual(
            selection["selected_ordinals"],
            [64, 213, 218, 328, 3034, 4382, 4514, 4644],
        )
        self.assertEqual(
            [item["ordinal"] for item in selection["samples"]],
            selection["selected_ordinals"],
        )
        self.assertTrue(
            all(
                item["maximum_concurrent_human_relations"]
                <= MAX_CONCURRENT_RELATIONS
                for item in selection["samples"]
            )
        )
        self.assertEqual(
            sum(not item["human_relation_count"] for item in selection["samples"]),
            1,
        )
        self.assertEqual(
            sorted(
                {
                    category
                    for item in selection["samples"]
                    for category in item["human_categories"]
                }
            ),
            ["adult", "baby", "child"],
        )
        source_audit = json.loads(
            (TASK_ROOT / "eval" / "2026-08-25_annotation-source-audit-v5.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(source_audit["schema"], "task309-vidor-source-audit/4")
        self.assertEqual(
            source_audit["annotation_inventory"]["schema"],
            "task309-vidor-source-inventory/4",
        )
        self.assertEqual(source_audit["candidate_record_count"], 4_802)
        projected = source_audit["annotation_inventory"][
            "projected_human_annotation_totals"
        ]
        self.assertEqual(
            {
                key: projected[key]
                for key in (
                    "source_with_human_count",
                    "source_with_at_least_two_human_tracks_count",
                    "source_with_covisible_human_pair_count",
                    "source_with_human_relation_count",
                    "covisible_human_pair_without_relation_count",
                    "human_object_instance_count",
                    "human_trajectory_box_count",
                    "publisher_generated_human_box_count",
                    "frame_clipped_human_box_count",
                    "human_relation_instance_count",
                    "human_relation_annotated_frame_count",
                )
            },
            {
                "source_with_human_count": 7_193,
                "source_with_at_least_two_human_tracks_count": 5_638,
                "source_with_covisible_human_pair_count": 5_571,
                "source_with_human_relation_count": 5_391,
                "covisible_human_pair_without_relation_count": 180,
                "human_object_instance_count": 21_749,
                "human_trajectory_box_count": 14_692_498,
                "publisher_generated_human_box_count": 14_141_010,
                "frame_clipped_human_box_count": 54,
                "human_relation_instance_count": 121_655,
                "human_relation_annotated_frame_count": 26_035_795,
            },
        )
        self.assertEqual(
            projected["human_object_categories"], ["adult", "baby", "child"]
        )
        self.assertEqual(len(projected["human_relation_predicates"]), 44)
        exclusion_counts = {
            reason: sum(
                item["reason_code"] == reason
                for item in source_audit["annotation_inventory"][
                    "exclusion_policy"
                ]["excluded"]
            )
            for reason in (
                "NO_COVISIBLE_HUMAN_PAIR",
                "HUMAN_RELATION_CONCURRENCY_GT_16",
                "HUMAN_LABEL_LAYOUT_INFEASIBLE",
            )
        }
        self.assertEqual(
            exclusion_counts,
            {
                "NO_COVISIBLE_HUMAN_PAIR": 2_264,
                "HUMAN_RELATION_CONCURRENCY_GT_16": 758,
                "HUMAN_LABEL_LAYOUT_INFEASIBLE": 11,
            },
        )
        self.assertEqual(
            selection["source_audit_sha256"],
            source_audit["audit_sha256"],
        )
        self.assertEqual(
            selection["candidate_inventory_sha256"],
            source_audit["candidate_inventory_sha256"],
        )
        audit_by_ordinal = {
            item["ordinal"]: item for item in source_audit["candidates"]
        }
        video_scope = source_audit["video_scope"]
        self.assertTrue(video_scope["decoded"])
        self.assertEqual(video_scope["materialized_video_count"], 8)
        self.assertEqual(
            video_scope["selected_candidate_ordinals"],
            selection["selected_ordinals"],
        )
        media_by_ordinal = {
            item["ordinal"]: item for item in video_scope["videos"]
        }
        for sample in selection["samples"]:
            audited = audit_by_ordinal[sample["ordinal"]]
            self.assertEqual(sample["source_ordinal"], audited["source_ordinal"])
            self.assertEqual(sample["sample_id"], audited["sample_id"])
            self.assertEqual(sample["source_sample_id"], audited["source_sample_id"])
            self.assertEqual(sample["frame_count"], audited["frame_count"])
            self.assertEqual(sample["human_object_count"], audited["object_count"])
            self.assertEqual(
                sample["human_trajectory_box_count"], audited["box_count"]
            )
            self.assertEqual(sample["human_relation_count"], audited["relation_count"])
            self.assertEqual(
                sample["maximum_concurrent_human_relations"],
                audited["maximum_concurrent_relations"],
            )
            self.assertEqual(
                sample["maximum_covisible_humans"],
                audited["maximum_covisible_humans"],
            )
            media = media_by_ordinal[sample["ordinal"]]
            self.assertEqual(sample["source_video_bytes"], media["bytes"])
            self.assertEqual(sample["source_video_sha256"], media["sha256"])
            self.assertEqual(sample["source_video_md5"], media["md5"])
            self.assertEqual(sample["frame_count"], media["decoded_frames"])

    def test_probe_encoding_accepts_profileless_publisher_codec(self) -> None:
        stderr = """Input #0, mov, from 'fixture.mp4':
  Stream #0:0: Video: vp6f, yuv420p, 500x375, 717 kb/s, 29.97 fps, 29.97 tbr
  Stream #0:1: Audio: mp3, 44100 Hz, stereo
Stream mapping:
"""
        with patch(
            "src.pipeline.render.subprocess.run",
            return_value=SimpleNamespace(stderr=stderr),
        ):
            facts = probe_encoding(Path("fixture.mp4"))
        self.assertEqual(facts.codec, "vp6f")
        self.assertEqual(facts.pixel_format, "yuv420p")
        self.assertEqual((facts.width, facts.height), (500, 375))
        self.assertAlmostEqual(facts.fps, 29.97)
        self.assertTrue(facts.has_audio)

    def test_final_create_once_publish_and_exact_resume(self) -> None:
        class FakeS3:
            def __init__(self) -> None:
                self.objects = {}
                self.put_count = 0

            def list_object_versions(self, **arguments):
                prefix = arguments["Prefix"]
                versions = [
                    {
                        "Key": key,
                        "VersionId": item["version_id"],
                        "IsLatest": True,
                        "Size": len(item["payload"]),
                    }
                    for key, item in self.objects.items()
                    if key.startswith(prefix)
                ]
                return {"Versions": versions, "DeleteMarkers": [], "IsTruncated": False}

            def put_object(self, **arguments):
                key = arguments["Key"]
                if key in self.objects or arguments["IfNoneMatch"] != "*":
                    raise AssertionError("fixture attempted a non-conditional overwrite")
                payload = arguments["Body"].read()
                self.put_count += 1
                self.objects[key] = {
                    "payload": payload,
                    "metadata": arguments["Metadata"],
                    "tags": dict(
                        item.split("=", 1)
                        for item in arguments["Tagging"].split("&")
                    ),
                    "version_id": f"fixture-version-{self.put_count}",
                }
                return {"VersionId": self.objects[key]["version_id"]}

            def head_object(self, **arguments):
                item = self.objects[arguments["Key"]]
                self.assert_version(item, arguments["VersionId"])
                return {
                    "ContentLength": len(item["payload"]),
                    "Metadata": item["metadata"],
                    "ServerSideEncryption": "AES256",
                    "ETag": '"fixture-etag"',
                }

            def get_object_tagging(self, **arguments):
                item = self.objects[arguments["Key"]]
                self.assert_version(item, arguments["VersionId"])
                return {
                    "TagSet": [
                        {"Key": key, "Value": value}
                        for key, value in item["tags"].items()
                    ]
                }

            def get_object(self, **arguments):
                item = self.objects[arguments["Key"]]
                self.assert_version(item, arguments["VersionId"])
                return {"Body": io.BytesIO(item["payload"])}

            @staticmethod
            def assert_version(item, version_id):
                if item["version_id"] != version_id:
                    raise AssertionError("fixture received a drifting VersionId")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = root / "prompt.txt"
            payload.write_text("fixture prompt", encoding="utf-8")
            client = FakeS3()
            key = (
                "final/taxonomy/Task_309_video_object_relation_annotation/"
                "Task_309_video_object_relation_annotation_000000001/prompt.txt"
            )
            metadata = {
                "task-id": "Task_309",
                "sample-id": "Task_309_video_object_relation_annotation_000000001",
                "pipeline-commit": "a" * 40,
                "generation-run-id": "b" * 64,
            }
            created, disposition = publish_file_create_once(
                client,
                path=payload,
                key=key,
                metadata=metadata,
            )
            self.assertEqual(disposition, "CREATED")
            self.assertEqual(created["full_stream_readback_status"], "PASS")
            resumed, disposition = publish_file_create_once(
                client,
                path=payload,
                key=key,
                metadata=metadata,
            )
            self.assertEqual(disposition, "SKIPPED_EXACT")
            self.assertEqual(resumed, created)
            self.assertEqual(client.put_count, 1)
            payload.write_text("different payload", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Final S3 head differs"):
                publish_file_create_once(
                    client,
                    path=payload,
                    key=key,
                    metadata=metadata,
                )
            self.assertEqual(client.put_count, 1)

    def test_versioned_raw_download_and_final_key_set(self) -> None:
        payload = b"version-bound-raw-payload"

        class FakeS3:
            def get_object(self, **arguments):
                self.arguments = arguments
                return {"Body": io.BytesIO(payload)}

        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "archive.zip"
            client = FakeS3()
            expected_sha256 = hashlib.sha256(payload).hexdigest()
            self.assertEqual(
                download_versioned_raw(
                    client,
                    bucket="fixture-bucket",
                    key="raw/exact/archive.zip",
                    version_id="fixture/version+id",
                    expected_bytes=len(payload),
                    expected_sha256=expected_sha256,
                    destination=destination,
                ),
                "CREATED",
            )
            self.assertEqual(destination.read_bytes(), payload)
            self.assertEqual(client.arguments["VersionId"], "fixture/version+id")
            self.assertEqual(
                download_versioned_raw(
                    client,
                    bucket="fixture-bucket",
                    key="raw/exact/archive.zip",
                    version_id="fixture/version+id",
                    expected_bytes=len(payload),
                    expected_sha256=expected_sha256,
                    destination=destination,
                ),
                "SKIPPED_EXACT",
            )
        keys = expected_final_keys(
            ["Task_309_video_object_relation_annotation_000000001"]
        )
        self.assertEqual(len(keys), 4)
        self.assertTrue(all(key.endswith(tuple(EXPECTED_SAMPLE_FILES)) for key in keys))

    def test_official_video_zip_root_materializes_to_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "validation-video.zip"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as output:
                output.writestr("video/0001/example.mp4", b"exact-video-bytes")
            dataset = root / "dataset"
            subprocess.run(
                [
                    sys.executable,
                    str(TASK_ROOT / "scripts" / "materialize_raw.py"),
                    "--archive",
                    str(archive),
                    "--dataset-root",
                    str(dataset),
                    "--expected-bytes",
                    str(archive.stat().st_size),
                    "--expected-sha256",
                    hashlib.sha256(archive.read_bytes()).hexdigest(),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                (dataset / "videos" / "validation" / "0001" / "example.mp4").read_bytes(),
                b"exact-video-bytes",
            )
            manifest = json.loads(
                (dataset / "manifests" / "validation-video.zip.json").read_text()
            )
            self.assertEqual(set(manifest["members"]), {"video/0001/example.mp4"})

    def _fixture(self, root: Path) -> tuple[Path, bytes]:
        dataset = root / "dataset"
        video_path = dataset / "videos" / "validation" / "0001" / "fixture.mp4"
        video_path.parent.mkdir(parents=True)
        writer = LosslessVideoWriter(video_path, width=160, height=120, fps=10.0)
        for fid in range(6):
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            frame[:, :, 0] = 18 + fid * 3
            frame[:, :, 1] = np.arange(160, dtype=np.uint8)[None, :]
            frame[:, :, 2] = np.arange(120, dtype=np.uint8)[:, None]
            writer.write(frame)
        writer.finish(6)
        trajectories = []
        for fid in range(6):
            trajectories.append(
                [
                    {
                        "tid": 0,
                        "bbox": {
                            "xmin": -2 if fid == 0 else 10 + fid,
                            "ymin": 12,
                            "xmax": 58 + fid,
                            "ymax": 105,
                        },
                        "generated": int(fid > 0),
                        "tracker": "none" if fid == 0 else "kcf",
                    },
                    {
                        "tid": 1,
                        "bbox": {
                            "xmin": 88 - fid,
                            "ymin": 48,
                            "xmax": 126 - fid,
                            "ymax": 104,
                        },
                        "generated": int(fid > 0),
                        "tracker": "none" if fid == 0 else "linear",
                    },
                    {
                        "tid": 2,
                        "bbox": {
                            "xmin": 42,
                            "ymin": 90,
                            "xmax": 150,
                            "ymax": 119,
                        },
                        "generated": 1,
                        "tracker": "mosse",
                    },
                ]
            )
        annotation = {
            "version": "VERSION 1.0",
            "video_id": "fixture",
            "video_hash": "0abc123",
            "video_path": "0001/fixture.mp4",
            "frame_count": 6,
            "fps": 10.0,
            "width": 160,
            "height": 120,
            "subject/objects": [
                {"tid": 0, "category": "adult"},
                {"tid": 1, "category": "child"},
                {"tid": 2, "category": "cup"},
            ],
            "trajectories": trajectories,
            "relation_instances": [
                {
                    "subject_tid": 0,
                    "object_tid": 1,
                    "predicate": "hold",
                    "begin_fid": 1,
                    "end_fid": 4,
                },
                {
                    "subject_tid": 0,
                    "object_tid": 2,
                    "predicate": "next_to",
                    "begin_fid": 0,
                    "end_fid": 6,
                },
                {
                    "subject_tid": 2,
                    "object_tid": 0,
                    "predicate": "touch",
                    "begin_fid": 2,
                    "end_fid": 5,
                },
                {
                    "subject_tid": 1,
                    "object_tid": 0,
                    "predicate": "watch",
                    "begin_fid": 4,
                    "end_fid": 6,
                },
            ],
        }
        raw = json.dumps(annotation, ensure_ascii=False).encode("utf-8")
        annotation_path = dataset / "annotations" / "validation" / "0001" / "fixture.json"
        annotation_path.parent.mkdir(parents=True)
        annotation_path.write_bytes(raw)
        (dataset / "annotations" / "training").mkdir(parents=True)
        manifest_path = dataset / "manifests" / "validation-video.zip.json"
        manifest_path.parent.mkdir(parents=True)
        manifest = {
            "schema": "task309-vidor-archive-members/1",
            "archive_name": "validation-video.zip",
            "archive_bytes": 123,
            "archive_sha256": "a" * 64,
            "kind": "videos",
            "member_count": 1,
            "members": {
                "video/0001/fixture.mp4": {
                    "bytes": video_path.stat().st_size,
                    "compressed_bytes": video_path.stat().st_size,
                    "crc32": "00000000",
                }
            },
        }
        manifest["manifest_sha256"] = hashlib.sha256(
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        manifest_path.write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )
        return dataset, raw

    def _raw_receipt(self, root: Path) -> Path:
        names = sorted(
            {
                "training-annotation.zip",
                "validation-annotation.zip",
                *OFFICIAL_VIDEO_ARCHIVES,
            }
        )
        objects = []
        for index, name in enumerate(names):
            sha256 = "a" * 64 if name == "validation-video.zip" else f"{index:064x}"
            size = 123 if name == "validation-video.zip" else index + 1
            objects.append(
                {
                    "key": (
                        "raw/taxonomy/"
                        "Task_309_video_object_relation_annotation_data-pipeline/"
                        f"{name}"
                    ),
                    "version_id": f"fixture-version-{index}",
                    "bytes": size,
                    "metadata_sha256": sha256,
                    "full_stream_readback_sha256": sha256,
                    "full_stream_readback_status": "PASS",
                    "server_side_encryption": "AES256",
                    "tags": {"Owner": "task-owner", "Stage": "Raw", "Task": "Task_309"},
                    "status": "SKIPPED_EXACT",
                }
            )
        receipt = {
            "schema": "task309-raw-source-receipt/1",
            "status": "PASS",
            "scope_complete": True,
            "object_count": len(objects),
            "total_bytes": sum(item["bytes"] for item in objects),
            "aws": {"prefix": RAW_S3_PREFIX + "/"},
            "objects": objects,
        }
        receipt["receipt_sha256"] = hashlib.sha256(
            json.dumps(
                receipt,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        path = root / "raw-source.json"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        return path

    def test_parser_and_half_open_relation_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset, raw = self._fixture(Path(temporary))
            annotation = parse_annotation(raw, expected_member="0001/fixture.json")
            self.assertEqual(annotation.video_hash_raw, "0abc123")
            self.assertEqual(annotation.clipped_box_count, 1)
            human_annotation = human_relation_annotation(annotation)
            self.assertEqual(
                [(item.tid, item.category) for item in human_annotation.objects],
                [(0, "adult"), (1, "child")],
            )
            self.assertEqual(human_annotation.clipped_box_count, 1)
            self.assertTrue(
                all(
                    box.tid in {0, 1}
                    for frame in human_annotation.trajectories
                    for box in frame
                )
            )
            self.assertEqual(
                [(item.subject_tid, item.predicate, item.object_tid) for item in human_annotation.relations],
                [(0, "hold", 1), (1, "watch", 0)],
            )
            self.assertEqual(color_for_tid(0), color_for_tid(0))
            self.assertNotEqual(color_for_tid(0), color_for_tid(1))
            renderer = FrameRenderer(human_annotation)
            self.assertEqual(
                _relation_label_text(human_annotation.relations[0]),
                "0:hold:1",
            )
            self.assertEqual(
                _relation_label_text(human_annotation.relations[1]),
                "1:watch:0",
            )
            observed = []
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            with (
                patch("src.pipeline.render.cv2.arrowedLine") as arrowed_line,
                patch("src.pipeline.render.cv2.polylines") as polylines,
                patch("src.pipeline.render.cv2.line") as connector_line,
            ):
                for fid in range(6):
                    rendered = renderer.render(frame, fid)
                    observed.append(
                        {(key[0], key[1], key[2]) for key in rendered.active_relation_keys}
                    )
            arrowed_line.assert_not_called()
            polylines.assert_not_called()
            connector_line.assert_not_called()
            renderer.finish()
            self.assertNotIn((0, 1, "hold"), observed[0])
            self.assertIn((0, 1, "hold"), observed[1])
            self.assertIn((0, 1, "hold"), observed[3])
            self.assertNotIn((0, 1, "hold"), observed[4])
            self.assertNotIn((0, 2, "next_to"), observed[0])
            self.assertNotIn((2, 0, "touch"), observed[2])
            self.assertNotIn((1, 0, "watch"), observed[3])
            self.assertIn((1, 0, "watch"), observed[4])
            self.assertIn((1, 0, "watch"), observed[5])
            missing_trajectory = json.loads(raw)
            missing_trajectory["trajectories"][2] = [
                item
                for item in missing_trajectory["trajectories"][2]
                if item["tid"] != 1
            ]
            with self.assertRaisesRegex(
                ValueError, "frame without both trajectories"
            ):
                parse_annotation(
                    json.dumps(missing_trajectory).encode("utf-8"),
                    expected_member="0001/fixture.json",
                )
            self.assertTrue(dataset.is_dir())

    def test_dense_source_is_excluded_and_retained_ids_stay_continuous(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset, raw = self._fixture(Path(temporary))
            dense = json.loads(raw)
            dense["video_id"] = "dense"
            dense["video_path"] = "0000/dense.mp4"
            predicates = [
                "above", "away", "behind", "beneath", "bite", "caress",
                "carry", "chase", "clean", "close", "cut", "drive", "feed",
                "get_off", "get_on", "grab", "hit",
            ]
            dense["relation_instances"] = [
                {
                    "subject_tid": 0,
                    "object_tid": 1,
                    "predicate": predicate,
                    "begin_fid": 0,
                    "end_fid": 6,
                }
                for predicate in predicates
            ]
            dense_path = (
                dataset / "annotations" / "validation" / "0000" / "dense.json"
            )
            dense_path.parent.mkdir(parents=True)
            dense_path.write_text(json.dumps(dense), encoding="utf-8")
            source = VidORSource(dataset, require_official_counts=False)
            candidates = source.candidates()
            sources = source.source_records()
            self.assertEqual(len(sources), 2)
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0].ordinal, 0)
            self.assertEqual(candidates[0].source_ordinal, 1)
            self.assertEqual(
                sources[0].maximum_concurrent_relations,
                MAX_CONCURRENT_RELATIONS + 1,
            )
            inventory = source.inventory_report()
            self.assertEqual(inventory["exclusion_policy"]["excluded_count"], 1)
            self.assertEqual(
                inventory["exclusion_policy"]["excluded"][0]["source_ordinal"],
                0,
            )

    def test_layout_infeasible_source_is_excluded_below_concurrency_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset, raw = self._fixture(Path(temporary))
            crowded = json.loads(raw)
            crowded["video_id"] = "crowded"
            crowded["video_path"] = "0000/crowded.mp4"
            predicates = [
                "above",
                "away",
                "behind",
                "beneath",
                "bite",
                "caress",
                "carry",
                "chase",
                "clean",
                "close",
                "cut",
                "drive",
                "feed",
            ]
            crowded["relation_instances"] = [
                {
                    "subject_tid": 0,
                    "object_tid": 1,
                    "predicate": predicate,
                    "begin_fid": 0,
                    "end_fid": 6,
                }
                for predicate in predicates
            ]
            path = (
                dataset / "annotations" / "validation" / "0000" / "crowded.json"
            )
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(crowded), encoding="utf-8")
            source = VidORSource(dataset, require_official_counts=False)
            candidates = source.candidates()
            self.assertEqual(len(candidates), 1)
            inventory = source.inventory_report()
            excluded = inventory["exclusion_policy"]["excluded"]
            self.assertEqual(len(excluded), 1)
            self.assertEqual(
                excluded[0]["reason_code"],
                "HUMAN_LABEL_LAYOUT_INFEASIBLE",
            )
            self.assertEqual(excluded[0]["label_layout_failure_fid"], 0)

    def test_covisible_human_negative_is_kept_and_single_human_is_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            dataset, raw = self._fixture(Path(temporary))
            negative = json.loads(raw)
            negative["video_id"] = "negative"
            negative["video_path"] = "0000/negative.mp4"
            negative["relation_instances"] = [
                item
                for item in negative["relation_instances"]
                if 2 in {item["subject_tid"], item["object_tid"]}
            ]
            negative_path = (
                dataset / "annotations" / "validation" / "0000" / "negative.json"
            )
            negative_path.parent.mkdir(parents=True)
            negative_path.write_text(json.dumps(negative), encoding="utf-8")

            single = json.loads(raw)
            single["video_id"] = "single"
            single["video_path"] = "0002/single.mp4"
            single["subject/objects"][1]["category"] = "cup"
            single["relation_instances"] = [
                item
                for item in single["relation_instances"]
                if item["subject_tid"] != item["object_tid"]
            ]
            single_path = (
                dataset / "annotations" / "validation" / "0002" / "single.json"
            )
            single_path.parent.mkdir(parents=True)
            single_path.write_text(json.dumps(single), encoding="utf-8")

            source = VidORSource(dataset, require_official_counts=False)
            candidates = source.candidates()
            self.assertEqual(len(candidates), 2)
            self.assertEqual(
                [item.relation_count for item in candidates],
                [0, 2],
            )
            self.assertTrue(all(item.maximum_covisible_humans >= 2 for item in candidates))
            excluded = source.inventory_report()["exclusion_policy"]["excluded"]
            self.assertEqual(len(excluded), 1)
            self.assertEqual(excluded[0]["reason_code"], "NO_COVISIBLE_HUMAN_PAIR")

    def test_label_shelves_never_overlap(self) -> None:
        placer = _LabelPlacer(240, 120)
        placed = [
            placer.place(
                text=f"predicate_{index}",
                color=(255, 255, 255),
                candidates=(),
                font_scale=0.32,
                text_thickness=1,
                padding=1,
                local_first=False,
            )
            for index in range(12)
        ]
        for index, first in enumerate(placed):
            for second in placed[index + 1 :]:
                self.assertFalse(
                    _rectangles_intersect(
                        first.rectangle,
                        second.rectangle,
                        gap=1,
                    )
                )

    def test_text_scale_is_one_point_five_times_legacy_base(self) -> None:
        self.assertEqual(TEXT_SCALE_MULTIPLIER, 1.5)
        _, font_scale, text_thickness, padding = _line_parameters(640, 360)
        self.assertAlmostEqual(font_scale, 0.9)
        self.assertEqual(text_thickness, 2)
        self.assertEqual(padding, 4)

    def test_generation_metadata_pixel_contract_and_exact_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset, _ = self._fixture(root)
            raw_receipt = self._raw_receipt(root)
            output = root / "output"
            config = PipelineConfig(
                dataset_root=dataset,
                output_root=output,
                repository_root=REPOSITORY_ROOT,
                video_archive_names=("validation-video.zip",),
                raw_source_receipt=raw_receipt,
                formal=False,
                require_official_counts=False,
            )
            source = VidORSource(dataset, require_official_counts=False)
            pipeline = Task309Pipeline(config, source)
            candidates = pipeline.candidates()
            self.assertEqual(len(candidates), 1)
            source_audit_path = root / "selected-source-audit.json"
            subprocess.run(
                [
                    sys.executable,
                    str(TASK_ROOT / "scripts" / "audit_source.py"),
                    "--dataset-root",
                    str(dataset),
                    "--output",
                    str(source_audit_path),
                    "--video-archive-name",
                    "validation-video.zip",
                    "--sample-indices",
                    "0",
                    "--decode-videos",
                    "--allow-fixture-counts",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            source_audit = json.loads(source_audit_path.read_text(encoding="utf-8"))
            self.assertEqual(source_audit["video_scope"]["selected_candidate_ordinals"], [0])
            self.assertEqual(source_audit["video_scope"]["materialized_video_count"], 1)
            self.assertEqual(source_audit["video_scope"]["videos"][0]["decoded_frames"], 6)
            selected = pipeline.select(candidates, sample_indices=(0,))
            created = pipeline.generate(selected)[0]
            self.assertEqual(created["status"], "CREATED")
            sample = output / candidates[0].sample_id
            self.assertEqual(
                {path.name for path in sample.iterdir()},
                {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"},
            )
            self.assertEqual((sample / "prompt.txt").read_bytes(), PROMPT.encode("utf-8"))
            metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
            validate_metadata(
                metadata,
                sample_id=candidates[0].sample_id,
                expected_commit=pipeline.generation_commit,
                require_1_2=True,
            )
            self.assertEqual(
                metadata["optional"]["relations"]["interval_semantics"],
                "begin_fid inclusive, end_fid exclusive",
            )
            policy = metadata["optional"]["annotation_policy"]
            self.assertEqual(policy["human_categories"], ["adult", "baby", "child"])
            self.assertEqual(policy["upstream"]["object_count"], 3)
            self.assertEqual(policy["retained"]["human_object_count"], 2)
            self.assertEqual(policy["upstream"]["relation_count"], 4)
            self.assertEqual(policy["retained"]["human_relation_count"], 2)
            self.assertEqual(
                [item["category"] for item in metadata["optional"]["objects"]],
                ["adult", "child"],
            )
            self.assertEqual(
                metadata["optional"]["render"]["relation_boundary_tolerance_frames"],
                0,
            )
            self.assertEqual(
                metadata["optional"]["render"]["outside_overlay_violation_pixels"],
                0,
            )
            self.assertEqual(
                metadata["optional"]["render"]["label_layout_status"],
                "PASS",
            )
            self.assertEqual(
                metadata["optional"]["render"]["label_overlap_tolerance"],
                0,
            )
            self.assertEqual(
                metadata["optional"]["source_video"]["archive_version_id"],
                next(
                    item["version_id"]
                    for item in json.loads(raw_receipt.read_text())["objects"]
                    if item["key"].endswith("/validation-video.zip")
                ),
            )
            self.assertEqual(
                metadata["optional"]["source_video"]["official_yfcc100m_video_hash"],
                "0abc123",
            )
            self.assertNotEqual(
                metadata["optional"]["source_video"]["md5"],
                metadata["optional"]["source_video"]["official_yfcc100m_video_hash"],
            )
            skipped = pipeline.generate(selected)[0]
            self.assertEqual(skipped["status"], "SKIPPED_EXACT")


if __name__ == "__main__":
    unittest.main()
