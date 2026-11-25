from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.sample import build_sample_metadata  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402
from scripts.build_manifests import load_generation_exclusions  # noqa: E402
from scripts.generate import (  # noqa: E402
    OUTPUT_FILES,
    full_receipt_accounting,
    install_local_sample,
    publish_s3_sample,
    validate_destination_prefix,
)
from scripts.publish_validation import validate_audit  # noqa: E402
from src.config import (  # noqa: E402
    EXPECTED_FULL_UNITS,
    FULL_MANIFEST_SCHEMA,
    canonical_sample_id,
)
from src.manifest import load_generation_manifest  # noqa: E402
from src.source import validate_prompt_payload  # noqa: E402


COMMIT = "1" * 40


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def selected_fixture(sample_id: str) -> tuple[dict[str, object], dict[str, bytes]]:
    payloads = {
        "input": b"input-video",
        "target": b"target-video",
        "reference": b"reference-jpeg",
    }
    source_id = "0123456789abcdef0123456789abcdef"
    prefix = f"01/23/45/{source_id}"
    instruction = "Render the video in watercolor style."
    prompt = json.dumps({
        "src_video_path": f"{prefix}_src_video.mp4",
        "tgt_video_path": f"{prefix}_tgt_video.mp4",
        "img_ref_path": f"{prefix}_img_ref.jpeg",
        "instructions": [instruction],
    }).encode()
    payloads["prompt"] = prompt
    selected = {
        "sample_id": sample_id,
        "canonical_ordinal": 0,
        "source_sample_id": source_id,
        "split": "train",
        "leakage_component_id": "2" * 64,
        "instruction": instruction,
        "strata": ["fixture"],
        "selection_reason": "fixture",
        "archive": {
            "bucket": "__OMNI_TV2V_BUCKET__", "shard": 167, "key": "raw/167.zip",
            "version_id": "version", "etag": "etag", "bytes": 100,
        },
        "members": {
            "prompt": {"path": f"{prefix}_prompt.txt", "bytes": len(prompt), "crc32": "00000000"},
            "input": {"path": f"{prefix}_src_video.mp4", "bytes": len(payloads["input"]), "crc32": "00000000"},
            "target": {"path": f"{prefix}_tgt_video.mp4", "bytes": len(payloads["target"]), "crc32": "00000000"},
            "reference": {"path": f"{prefix}_img_ref.jpeg", "bytes": len(payloads["reference"]), "crc32": "00000000"},
        },
        "input": {"bytes": len(payloads["input"]), "sha256": digest(payloads["input"]), "width": 16, "height": 8, "average_rate": "10/1", "frame_count": 3},
        "target": {"bytes": len(payloads["target"]), "sha256": digest(payloads["target"]), "width": 16, "height": 8, "average_rate": "10/1", "frame_count": 3},
        "reference": {"bytes": len(payloads["reference"]), "sha256": digest(payloads["reference"]), "width": 16, "height": 8},
    }
    return selected, payloads


class Task7PipelineTests(unittest.TestCase):
    def test_publisher_cli_imports_from_a_clean_environment(self) -> None:
        result = subprocess.run(
            [sys.executable, str(TASK_ROOT / "scripts" / "publish_validation.py"), "--help"],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--destination-prefix", result.stdout)

    def test_frozen_gate_b_selection(self) -> None:
        manifest = load_generation_manifest(TASK_ROOT / "eval" / "2026-09-03_gate-b-selection.json")
        self.assertEqual(len(manifest["samples"]), 8)
        self.assertEqual(manifest["samples"][0]["canonical_ordinal"], 0)
        self.assertEqual(manifest["samples"][-1]["canonical_ordinal"], EXPECTED_FULL_UNITS - 1)
        covered = {value for sample in manifest["samples"] for value in sample["strata"]}
        self.assertIn("duration:short-tail", covered)
        self.assertIn("split:validation", covered)
        self.assertIn("split:test", covered)

    def test_canonical_sample_id_range_is_frozen(self) -> None:
        self.assertTrue(canonical_sample_id(0).endswith("_000000000"))
        self.assertTrue(canonical_sample_id(EXPECTED_FULL_UNITS - 1).endswith("_000079337"))
        for value in (-1, EXPECTED_FULL_UNITS, True, 1.0):
            with self.assertRaises(ValueError):
                canonical_sample_id(value)

    def test_builds_canonical_five_part_sample_and_resumes_exactly(self) -> None:
        sample_id = canonical_sample_id(0)
        selected, payloads = selected_fixture(sample_id)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sample_root = root / "build" / sample_id
            (sample_root / "reference").mkdir(parents=True)
            (sample_root / "input_video.mp4").write_bytes(payloads["input"])
            (sample_root / "target_video.mp4").write_bytes(payloads["target"])
            (sample_root / "reference" / "reference_image1.jpeg").write_bytes(payloads["reference"])
            metadata = build_sample_metadata(sample_root=sample_root, selected=selected, pipeline_commit=COMMIT)
            result = validate_sample_directory(sample_root, expected_commit=COMMIT)
            self.assertEqual(result["payload_object_count"], 5)
            self.assertEqual(metadata["source"]["sample_id"], selected["source_sample_id"])
            output = root / "output"
            output.mkdir()
            first = install_local_sample(sample_root, output, COMMIT)
            second = install_local_sample(sample_root, output, COMMIT)
            self.assertFalse(first["resumed"])
            self.assertTrue(second["resumed"])
            self.assertEqual({item["relative"].split("/", 1)[1] for item in second["objects"]}, set(OUTPUT_FILES))

    def test_partial_local_sample_fails_closed(self) -> None:
        sample_id = canonical_sample_id(0)
        selected, payloads = selected_fixture(sample_id)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sample_root = root / "build" / sample_id
            (sample_root / "reference").mkdir(parents=True)
            (sample_root / "input_video.mp4").write_bytes(payloads["input"])
            (sample_root / "target_video.mp4").write_bytes(payloads["target"])
            (sample_root / "reference" / "reference_image1.jpeg").write_bytes(payloads["reference"])
            build_sample_metadata(sample_root=sample_root, selected=selected, pipeline_commit=COMMIT)
            output = root / "output"
            (output / sample_id).mkdir(parents=True)
            (output / sample_id / "prompt.txt").write_text("partial")
            with self.assertRaisesRegex(FileExistsError, "partial"):
                install_local_sample(sample_root, output, COMMIT)

    def test_full_s3_resume_fills_only_byte_identical_missing_objects(self) -> None:
        class FakeS3:
            def __init__(self) -> None:
                self.objects = {}
                self.put_keys = []

            def _head(self, key: str) -> dict[str, object]:
                item = self.objects[key]
                return {
                    "ContentLength": len(item["body"]),
                    "Metadata": {"sha256": item["sha256"]},
                    "VersionId": item["version_id"],
                    "ChecksumSHA256": item["checksum"],
                    "ServerSideEncryption": "AES256",
                    "ETag": item["etag"],
                }

            def head_object(self, *, Key: str, **_: object) -> dict[str, object]:
                if Key not in self.objects:
                    error = RuntimeError("missing")
                    error.response = {"Error": {"Code": "404"}}
                    raise error
                return self._head(Key)

            def get_object(self, *, Key: str, **_: object) -> dict[str, object]:
                item = self.objects[Key]
                return {
                    "Body": io.BytesIO(item["body"]),
                    "VersionId": item["version_id"],
                    "ChecksumSHA256": item["checksum"],
                }

            def get_object_tagging(self, **_: object) -> dict[str, object]:
                return {"TagSet": [
                    {"Key": "Owner", "Value": "task-owner"},
                    {"Key": "Task", "Value": "Task_7"},
                ]}

            def put_object(self, *, Key: str, Body: object, Metadata: dict[str, str], **_: object) -> None:
                self.put_keys.append(Key)
                body = Body.read()
                self.objects[Key] = {
                    "body": body,
                    "sha256": Metadata["sha256"],
                    "version_id": f"version-{len(self.objects)}",
                    "checksum": f"checksum-{len(self.objects)}",
                    "etag": f"etag-{len(self.objects)}",
                }

        sample_id = canonical_sample_id(0)
        selected, payloads = selected_fixture(sample_id)
        with tempfile.TemporaryDirectory() as temporary:
            sample_root = Path(temporary) / sample_id
            (sample_root / "reference").mkdir(parents=True)
            (sample_root / "input_video.mp4").write_bytes(payloads["input"])
            (sample_root / "target_video.mp4").write_bytes(payloads["target"])
            (sample_root / "reference" / "reference_image1.jpeg").write_bytes(payloads["reference"])
            build_sample_metadata(sample_root=sample_root, selected=selected, pipeline_commit=COMMIT)
            client = FakeS3()
            existing_key = f"final/task/{sample_id}/input_video.mp4"
            existing_body = (sample_root / "input_video.mp4").read_bytes()
            client.objects[existing_key] = {
                "body": existing_body,
                "sha256": digest(existing_body),
                "version_id": "version-existing",
                "checksum": "checksum-existing",
                "etag": "etag-existing",
            }
            result = publish_s3_sample(
                client,
                sample_root,
                "s3://__OMNI_RV2V_BUCKET__/final/task/",
                allow_partial_resume=True,
            )
            self.assertTrue(result["resumed"])
            self.assertEqual(len(client.put_keys), len(OUTPUT_FILES) - 1)
            self.assertNotIn(existing_key, client.put_keys)

    def test_prompt_and_destination_contracts(self) -> None:
        sample_id = canonical_sample_id(0)
        selected, payloads = selected_fixture(sample_id)
        validate_prompt_payload(selected, payloads["prompt"])
        changed = json.loads(payloads["prompt"])
        changed["instructions"] = ["Relight the scene."]
        with self.assertRaises(ValueError):
            validate_prompt_payload(selected, json.dumps(changed).encode())
        validate_destination_prefix(
            "s3://__OMNI_RV2V_BUCKET__/validation/Task_7_reference_guided_global_style_transfer/"
            f"runs/{'a' * 64}/gate-b/"
        )
        validate_destination_prefix(
            "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/Task_7_reference_guided_global_style_transfer/",
            FULL_MANIFEST_SCHEMA,
        )
        with self.assertRaises(ValueError):
            validate_destination_prefix("s3://__OMNI_RV2V_BUCKET__/final/taxonomy/Task_7/")
        with self.assertRaises(ValueError):
            validate_destination_prefix(
                "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/Task_7_reference_guided_global_style_transfer/run/",
                FULL_MANIFEST_SCHEMA,
            )

    def test_full_receipt_accounts_for_failures_without_silent_omissions(self) -> None:
        manifest = {
            "source_candidate_count": 7,
            "pre_generation_excluded_count": 2,
            "pre_generation_exclusions": [{"source_sample_id": "a"}, {"source_sample_id": "b"}],
            "generation_excluded_count": 1,
            "generation_exclusions": [{"sample_id": "permanent"}],
            "samples": [{}, {}, {}, {}],
        }
        accounting = full_receipt_accounting(
            manifest,
            attempted_count=3,
            completed=[{"resumed": False}, {"resumed": True}],
            failures=[{"sample_id": "failed"}],
        )
        self.assertEqual(accounting["status"], "INCOMPLETE")
        self.assertEqual(accounting["processed_sample_count"], 1)
        self.assertEqual(accounting["skipped_sample_count"], 1)
        self.assertEqual(accounting["failed_sample_count"], 1)
        self.assertEqual(accounting["unattempted_sample_count"], 1)
        self.assertEqual(accounting["generation_excluded_count"], 1)
        self.assertEqual(accounting["candidate_accounting_count"], 7)

    def test_generation_exclusion_must_match_frozen_sample_identity(self) -> None:
        selected, _ = selected_fixture(canonical_sample_id(0))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "exclusions.json"
            path.write_text(json.dumps({"exclusions": [{
                "sample_id": selected["sample_id"],
                "source_sample_id": selected["source_sample_id"],
                "reason": "Permanent source decode failure",
                "evidence": "receipt.json#sample_failed",
            }]}))
            exclusions = load_generation_exclusions(path, [selected])
            self.assertEqual(exclusions[0]["canonical_ordinal"], 0)
            changed = json.loads(path.read_text())
            changed["exclusions"][0]["source_sample_id"] = "f" * 32
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "frozen Full roster"):
                load_generation_exclusions(path, [selected])

    def test_publisher_requires_matching_pass_audit(self) -> None:
        run_id = "a" * 64
        audit = {
            "schema_version": "rv2v-task7-validation-audit/1",
            "status": "PASS",
            "task": "Task_7_reference_guided_global_style_transfer",
            "generation_run_id": run_id,
            "sample_count": 8,
            "payload_object_count": 40,
        }
        validate_audit(audit, run_id)
        audit["generation_run_id"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "run identity"):
            validate_audit(audit, run_id)


if __name__ == "__main__":
    unittest.main()
