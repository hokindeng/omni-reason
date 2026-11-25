from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np
except ImportError:  # The production teacher environments provide both packages.
    cv2 = None
    np = None

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(TASK_ROOT / "scripts"))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


full = load("task264_generate_full", TASK_ROOT / "scripts" / "generate_full.py")
audit = load("task264_audit_full", TASK_ROOT / "scripts" / "audit_full.py")
pack = load(
    "task264_package_validation", TASK_ROOT / "scripts" / "package_validation.py"
)
annotations = load(
    "task264_robotseg_annotations", TASK_ROOT / "scripts" / "robotseg_annotations.py"
)
reuse = load("task264_reuse_full", TASK_ROOT / "scripts" / "reuse_full.py")
method_f = (
    load("task264_method_f", TASK_ROOT / "scripts" / "teacher" / "run_method_f.py")
    if cv2 is not None
    else None
)


def reference_erode(mask: np.ndarray, radius: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.erode(mask.astype(np.uint8), kernel) > 0


def reference_dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def reference_component_core(
    mask: np.ndarray, radius: int, fallback_radius: int = 2
) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), 8
    )
    output = np.zeros_like(mask)
    for component in range(1, count):
        region = labels == component
        if int(stats[component, cv2.CC_STAT_AREA]) < 8:
            continue
        inner = reference_erode(region, radius)
        if inner.any():
            output |= inner
            continue
        distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
        y, x = np.unravel_index(int(np.argmax(distance)), distance.shape)
        seed = np.zeros_like(mask)
        seed[y, x] = True
        output |= np.logical_and(reference_dilate(seed, fallback_radius), region)
    return output


class FullContractTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required")
    def test_decoded_video_digest_ignores_container_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outputs = [root / "first.mkv", root / "second.mkv"]
            for output in outputs:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=red:s=16x16:r=2:d=1",
                        "-c:v",
                        "ffv1",
                        str(output),
                    ],
                    check=True,
                )
            self.assertEqual(
                annotations.decoded_video_sha256(outputs[0]),
                annotations.decoded_video_sha256(outputs[1]),
            )

    @unittest.skipIf(cv2 is None, "OpenCV is verified in the frozen teacher venv")
    def test_method_f_component_core_optimization_is_pixel_exact(self):
        random = np.random.default_rng(264)
        cases = []
        for _index in range(30):
            mask = random.random((73, 91)) > 0.93
            mask = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            cases.append(mask)
        edge_case = np.zeros((73, 91), dtype=bool)
        edge_case[:17, :13] = True
        edge_case[30:33, 40:52] = True
        cases.append(edge_case)
        for mask in cases:
            for radius, fallback in ((1, 1), (3, 2)):
                self.assertTrue(
                    np.array_equal(
                        method_f.component_core(mask, radius, fallback),
                        reference_component_core(mask, radius, fallback),
                    )
                )

    def test_async_checkpoint_snapshots_are_immutable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoints" / "sample.json"
            checkpoint.parent.mkdir()
            observed = []

            def record(path, uri):
                observed.append((json.loads(path.read_text())["state"], uri))
                return {"ok": True}

            with mock.patch.object(full, "put_create_only", side_effect=record):
                publisher = full.CheckpointPublisher(root, "s3://durable/task")
                for state_name in ("source_ready", "robotseg_ready"):
                    full.atomic_json(
                        checkpoint,
                        {"short": "sample", "state": state_name},
                    )
                    publisher.publish(
                        checkpoint, {"short": "sample", "state": state_name}
                    )
                publisher.close()
            self.assertEqual(
                [state for state, _uri in observed],
                ["source_ready", "robotseg_ready"],
            )

    def test_s3_uri_is_strict(self):
        self.assertEqual(full.s3parts("s3://bucket/a/b"), ("bucket", "a/b"))
        with self.assertRaises(ValueError):
            full.s3parts("https://bucket/a")

    def test_robotseg_annotation_inventory_is_exact_and_fail_closed(self):
        selection = json.loads(
            (TASK_ROOT / "config" / "validation_selection.json").read_text()
        )
        episode = selection["episodes"][0]
        selected = episode["source_objects"]["video"]
        entry = {
            "schema_version": annotations.ENTRY_SCHEMA,
            "selection_index": 0,
            "selection_short": annotations.short_name(0, episode),
            "episode_id": episode["episode_id"],
            "frames": int(episode["frames"]),
            "source_video": {
                "key": selected["Key"],
                "etag": str(selected["ETag"]).strip('"'),
                "bytes": int(selected["Size"]),
            },
            "source_keep_decoded_sha256": "3" * 64,
            "artifact": {
                "s3_uri": (
                    f"{annotations.ANNOTATION_PREFIX}/objects/44/"
                    f"{'4' * 64}.mp4"
                ),
                "version_id": "version-1",
                "etag": "etag",
                "bytes": 123,
                "sha256": "4" * 64,
            },
            "robotseg_commit": annotations.ROBOTSEG_COMMIT,
            "checkpoint_sha256": annotations.CHECKPOINT_SHA256,
            "materializer_commit": "5" * 40,
            "decoded_media": {
                "frames": int(episode["frames"]),
                "width": 1280,
                "height": 720,
                "fps": 15.0,
            },
            "entry_digest": "",
        }
        entry["entry_digest"] = annotations.canonical_digest(
            entry, "entry_digest"
        )
        inventory = {
            "schema_version": annotations.INVENTORY_SCHEMA,
            "task": "Task_264_robot_masked_action_visualization",
            "materializer_commit": "5" * 40,
            "selection_sha256": annotations.sha256_from_json_file_data(selection),
            "indices": [0],
            "entry_count": 1,
            "entries": [entry],
            "inventory_digest": "",
        }
        inventory["inventory_digest"] = annotations.canonical_digest(
            inventory, "inventory_digest"
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "inventory.json"
            path.write_text(json.dumps(inventory))
            loaded = annotations.load_inventory(
                path, selection=selection, required_indices=[0]
            )
            self.assertEqual(loaded["entries_by_index"][0], entry)
            with self.assertRaisesRegex(RuntimeError, "exactly match"):
                annotations.load_inventory(
                    path, selection=selection, required_indices=[0, 1]
                )
            inventory["entries"][0]["artifact"]["sha256"] = "6" * 64
            path.write_text(json.dumps(inventory))
            with self.assertRaisesRegex(RuntimeError, "annotation"):
                annotations.load_inventory(
                    path, selection=selection, required_indices=[0]
                )

    def test_audit_media_record_includes_canonical_file_name(self):
        self.assertEqual(
            audit.metadata_media("input_video.mp4", {"width": 1}),
            {"file": "input_video.mp4", "width": 1},
        )

    def test_resumed_audit_checkpoint_is_bound_to_current_versions(self):
        sample_id = "Task_264_robot_masked_action_visualization_000000000"
        files = {
            name: {
                "Key": f"final/task/samples/{sample_id}/{name}",
                "VersionId": f"v-{index}",
                "ETag": f'"etag-{index}"',
                "Size": 100 + index,
            }
            for index, name in enumerate(audit.NAMES)
        }
        summary = {
            "sample_id": sample_id,
            "source_sample_id": "source-0",
            "sample_fingerprint": "fingerprint-0",
            "objects": [
                audit.inventory_record(files[name]) for name in reversed(audit.NAMES)
            ],
        }
        audit.validate_resumed_summary(
            summary,
            sample_id=sample_id,
            expected_source_id="source-0",
            files=files,
        )
        files["metadata.json"]["VersionId"] = "replacement-version"
        with self.assertRaisesRegex(RuntimeError, "stale audit checkpoint inventory"):
            audit.validate_resumed_summary(
                summary,
                sample_id=sample_id,
                expected_source_id="source-0",
                files=files,
            )

    def test_validation_split_default_is_unchanged(self):
        episode = json.loads(
            (TASK_ROOT / "config" / "validation_selection.json").read_text()
        )["episodes"][0]
        media = {
            "width": 1280,
            "height": 720,
            "fps": 15.0,
            "num_frames": int(episode["frames"]),
        }
        objects = {
            role: {
                "bucket": "__OMNI_TV2V_BUCKET__",
                "key": episode["source_objects"][role]["Key"],
                "version_id": "test-version",
                "etag": "test",
                "bytes": int(episode["source_objects"][role]["Size"]),
                "last_modified": "test",
            }
            for role in ("metadata", "trajectory", "video")
        }
        metadata = pack.canonical_metadata(
            episode=episode,
            sample_id="Task_264_robot_masked_action_visualization_000000000",
            input_media=media,
            target_media=media,
            source_objects=objects,
            producing_commit="a" * 40,
            robotseg_mask_sha256="1" * 64,
        )
        self.assertEqual(metadata["source"]["split"], "validation-unseen-lab")
        changed_annotation = pack.canonical_metadata(
            episode=episode,
            sample_id="Task_264_robot_masked_action_visualization_000000000",
            input_media=media,
            target_media=media,
            source_objects=objects,
            producing_commit="a" * 40,
            robotseg_mask_sha256="9" * 64,
        )
        self.assertNotEqual(
            metadata["identity"]["sample_fingerprint"],
            changed_annotation["identity"]["sample_fingerprint"],
        )

    def test_full_split_is_explicit(self):
        episode = json.loads(
            (TASK_ROOT / "config" / "validation_selection.json").read_text()
        )["episodes"][0]
        media = {
            "width": 1280,
            "height": 720,
            "fps": 15.0,
            "num_frames": int(episode["frames"]),
        }
        objects = {
            role: {
                "bucket": "__OMNI_TV2V_BUCKET__",
                "key": episode["source_objects"][role]["Key"],
                "version_id": "test-version",
                "etag": "test",
                "bytes": int(episode["source_objects"][role]["Size"]),
                "last_modified": "test",
            }
            for role in ("metadata", "trajectory", "video")
        }
        metadata = pack.canonical_metadata(
            episode=episode,
            sample_id="Task_264_robot_masked_action_visualization_000000000",
            input_media=media,
            target_media=media,
            source_objects=objects,
            producing_commit="b" * 40,
            robotseg_mask_sha256="2" * 64,
            source_split="full-eligible-droid-1.0.1",
        )
        self.assertEqual(metadata["source"]["split"], "full-eligible-droid-1.0.1")

    def test_full_metadata_writer_preserves_canonical_order(self):
        episode = json.loads(
            (TASK_ROOT / "config" / "validation_selection.json").read_text()
        )["episodes"][0]
        media = {
            "width": 1280,
            "height": 720,
            "fps": 15.0,
            "num_frames": int(episode["frames"]),
        }
        objects = {
            role: {
                "bucket": "__OMNI_TV2V_BUCKET__",
                "key": episode["source_objects"][role]["Key"],
                "version_id": "test-version",
                "etag": "test",
                "bytes": int(episode["source_objects"][role]["Size"]),
                "last_modified": "test",
            }
            for role in ("metadata", "trajectory", "video")
        }
        commit = "d" * 40
        sample_id = "Task_264_robot_masked_action_visualization_000000000"
        metadata = pack.canonical_metadata(
            episode=episode,
            sample_id=sample_id,
            input_media=media,
            target_media=media,
            source_objects=objects,
            producing_commit=commit,
            robotseg_mask_sha256="3" * 64,
            source_split="full-eligible-droid-1.0.1",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metadata.json"
            full.atomic_metadata(path, metadata)
            written = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(
            list(written),
            [
                "schema_version",
                "sample_id",
                "task",
                "source",
                "media",
                "pipeline",
                "optional",
                "identity",
            ],
        )
        self.assertEqual(list(written["task"]), ["id", "name", "modality"])
        self.assertEqual(
            list(written["source"]), ["dataset", "split", "sample_id", "uri"]
        )
        self.assertEqual(list(written["media"]), ["input", "target"])
        self.assertEqual(
            list(written["media"]["input"]),
            ["file", "width", "height", "fps", "num_frames"],
        )
        self.assertEqual(list(written["pipeline"]), ["name", "version", "commit"])
        self.assertEqual(written["pipeline"]["version"], "method-f.1.2")

    def test_verified_reuse_rewrites_only_pipeline_provenance(self):
        episode = json.loads(
            (TASK_ROOT / "config" / "validation_selection.json").read_text()
        )["episodes"][0]
        media = {
            "width": 1280,
            "height": 720,
            "fps": 15.0,
            "num_frames": int(episode["frames"]),
        }
        source_objects = {
            role: {
                "bucket": "__OMNI_TV2V_BUCKET__",
                "key": episode["source_objects"][role]["Key"],
                "version_id": f"version-{role}",
                "etag": "etag",
                "bytes": int(episode["source_objects"][role]["Size"]),
                "last_modified": "test",
            }
            for role in ("metadata", "trajectory", "video")
        }
        old_commit = "a" * 40
        new_commit = "b" * 40
        identifier = "Task_264_robot_masked_action_visualization_000000000"
        metadata = pack.canonical_metadata(
            episode=episode,
            sample_id=identifier,
            input_media=media,
            target_media=media,
            source_objects=source_objects,
            producing_commit=old_commit,
            robotseg_mask_sha256="4" * 64,
            source_split="full-eligible-droid-1.0.1",
        )
        entry = {
            "selection_index": 0,
            "sample_id": identifier,
            "source_episode_id": episode["episode_id"],
        }
        reuse.validate_legacy_metadata(
            metadata,
            entry,
            episode,
            {"legacy_generation_commit": old_commit},
        )
        transformed = reuse.transformed_metadata(metadata, new_commit)
        self.assertEqual(transformed["pipeline"]["version"], "method-f.1.2")
        self.assertEqual(transformed["pipeline"]["commit"], new_commit)
        self.assertEqual(transformed["identity"], metadata["identity"])
        for field in ("task", "source", "media", "optional"):
            self.assertEqual(transformed[field], metadata[field])

    def test_reuse_archive_map_requires_exact_repair_identity_and_coverage(self):
        identifier = "Task_264_robot_masked_action_visualization_000000000"
        prefix = "final/taxonomy/Task_264_robot_masked_action_visualization/"
        objects = []
        payload = []
        for index, name in enumerate(reuse.CANONICAL_NAMES):
            relative = f"samples/{identifier}/{name}"
            objects.append(
                {
                    "key": prefix + relative,
                    "version_id": f"source-version-{index}",
                    "etag": f"etag-{index}",
                    "bytes": 100 + index,
                    "sha256": str(index) * 64,
                }
            )
            payload.append(
                {
                    "relative_key": relative,
                    "source_version_id": f"source-version-{index}",
                    "archive_version_id": f"archive-version-{index}",
                    "size": 100 + index,
                    "etag": f"etag-{index}",
                }
            )
        plan = {
            "canonical_source_prefix": "s3://__OMNI_TV2V_BUCKET__/" + prefix,
            "entries": [
                {
                    "disposition": "delivered",
                    "legacy_receipt": {"canonical_objects": objects},
                }
            ],
        }
        audit = {
            "source_prefix": plan["canonical_source_prefix"],
            "payload_objects": payload,
            "payload_object_count": 4,
        }
        mapped = reuse.archive_map(plan, audit)
        self.assertEqual(mapped[payload[0]["relative_key"]]["sha256"], "0" * 64)
        audit["payload_objects"][0]["source_version_id"] = "drift"
        with self.assertRaisesRegex(RuntimeError, "archive identity"):
            reuse.archive_map(plan, audit)

    def test_reuse_accepts_official_repair_audit_digest_convention(self):
        audit = {
            "schema_version": reuse.REPAIR_AUDIT_SCHEMA,
            "workflow": "engineering-workflow/3.5.0",
            "task": {"id": reuse.TASK_ID, "name": reuse.TASK_NAME},
            "archive_verified": True,
            "source_empty": True,
            "permanent_version_deletes": 0,
            "audit_digest": None,
        }
        audit["audit_digest"] = reuse.repair_record_digest(
            audit, "audit_digest"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "repair-audit.json"
            path.write_text(json.dumps(audit), encoding="utf-8")
            self.assertEqual(reuse.load_repair_audit(path), audit)
            audit["source_empty"] = False
            path.write_text(json.dumps(audit), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "not an exact successful"):
                reuse.load_repair_audit(path)

    def test_server_side_reuse_is_create_only_and_version_bound(self):
        source_head = {
            "VersionId": "archive-version",
            "ETag": '"etag"',
            "ContentLength": 123,
            "Metadata": {"sha256": "a" * 64},
        }
        destination_head = {
            "VersionId": "new-version",
            "ETag": '"etag"',
            "ContentLength": 123,
            "Metadata": {"sha256": "a" * 64},
        }
        with mock.patch.object(
            reuse,
            "head_optional",
            side_effect=[None, destination_head],
        ), mock.patch.object(reuse.subprocess, "run") as invoked:
            invoked.return_value.returncode = 0
            invoked.return_value.stderr = ""
            observed = reuse.copy_create_only(
                source_bucket="__OMNI_TV2V_BUCKET__",
                source_key="archive/task/input_video.mp4",
                source_version_id=source_head["VersionId"],
                destination_bucket="__OMNI_TV2V_BUCKET__",
                destination_key="final/task/input_video.mp4",
                expected_sha256="a" * 64,
                expected_bytes=123,
            )
        command = invoked.call_args.args[0]
        self.assertIn("--if-none-match", command)
        self.assertIn("*", command)
        copy_source = command[command.index("--copy-source") + 1]
        self.assertIn("versionId=archive-version", copy_source)
        self.assertEqual(observed["version_id"], "new-version")

    def test_pruned_receipt_resumes_from_versioned_heads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sample_id = "Task_264_robot_masked_action_visualization_000000000"
            receipt_dir = root / "package" / "receipts"
            receipt_dir.mkdir(parents=True)
            commit = "c" * 40
            (root / "run-identity.json").write_text(
                json.dumps({"producing_commit": commit})
            )
            items = [
                {
                    "key": f"final/task/samples/{sample_id}/{name}",
                    "version_id": "v1",
                    "etag": "etag",
                    "bytes": 123,
                    "sha256": "digest",
                }
                for name in (
                    "input_video.mp4",
                    "prompt.txt",
                    "target_video.mp4",
                    "metadata.json",
                )
            ]
            (receipt_dir / f"{sample_id}.json").write_text(
                json.dumps(
                    {
                        "schema_version": "task264-full-sample-receipt/1",
                        "sample_id": sample_id,
                        "producing_commit": commit,
                        "canonical_objects": items,
                    }
                )
            )
            head = {
                "VersionId": "v1",
                "ETag": '"etag"',
                "ContentLength": 123,
                "Metadata": {"sha256": "digest"},
            }
            with mock.patch.object(full, "head_optional", return_value=head):
                observed = full.verify_receipt(root, 0, "s3://bucket/final/task/")
            self.assertEqual(observed["sample_id"], sample_id)

    def test_quality_failure_is_an_explicit_exclusion_not_a_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            quality = root / "quality" / "005_example"
            quality.mkdir(parents=True)
            checkpoint = {
                "selection_index": 5,
                "episode_id": "source-5",
                "proxy_tier": "quarantine",
                "flags": ["low_gripper_geometry_recall"],
                "metrics": {"empty_frames": 18},
            }
            receipt = full.exclusion_receipt(
                quality, checkpoint, "d" * 40, []
            )
            self.assertEqual(
                receipt["disposition"], "excluded_machine_quality"
            )
            self.assertEqual(receipt["flags"], checkpoint["flags"])
            self.assertFalse((root / "package" / "samples").exists())

    def test_quality_exclusion_may_be_bound_by_nonpass_tier_without_flags(self):
        self.assertTrue(
            reuse.is_machine_exclusion({"proxy_tier": "quarantine", "flags": []})
        )
        self.assertFalse(
            reuse.is_machine_exclusion({"proxy_tier": "proxy_pass", "flags": []})
        )

    def test_complete_disposition_manifest_allows_quality_exclusions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            receipts = root / "package" / "receipts"
            exclusions = root / "package" / "exclusions"
            receipts.mkdir(parents=True)
            exclusions.mkdir(parents=True)
            task = "Task_264_robot_masked_action_visualization"
            (receipts / f"{task}_000000000.json").write_text(
                json.dumps({"disposition": "delivered"})
            )
            (exclusions / f"{task}_000000001.json").write_text(
                json.dumps({"disposition": "excluded_machine_quality"})
            )
            selection = root / "selection.json"
            selection.write_text(json.dumps({"episodes": [{}, {}]}))
            episodes = [
                {"episode_id": "source-0"},
                {"episode_id": "source-1"},
            ]
            manifest = full.finalize_disposition_manifest(
                root, selection, episodes, "e" * 40, None
            )
            self.assertEqual(manifest["candidate_count"], 2)
            self.assertEqual(manifest["delivered_count"], 1)
            self.assertEqual(manifest["excluded_count"], 1)
            self.assertEqual(
                [entry["disposition"] for entry in manifest["entries"]],
                ["delivered", "excluded_machine_quality"],
            )
            self.assertEqual(
                full.finalize_disposition_manifest(
                    root, selection, episodes, "e" * 40, None
                ),
                manifest,
            )


if __name__ == "__main__":
    unittest.main()
