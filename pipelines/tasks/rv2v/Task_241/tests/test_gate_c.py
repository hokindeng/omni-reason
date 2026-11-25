from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.audit_validation import wrong_reference_plan
from src.pipeline.config import (
    FINAL_URI,
    FULL_SELECTION_SCHEMA,
    SOURCE_ARCHIVE_SHA256,
    SOURCE_DATASET,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    sample_id_for,
)
from src.pipeline.full import OUTPUT_FILES, selected_range, validate_full_manifest
from src.pipeline.publication import publish_sample, validate_final_prefix


def manifest_row(selection_index: int, algorithm: str, index: int) -> dict:
    return {
        "selection_index": selection_index,
        "sample_id": sample_id_for(algorithm, index),
        "algorithm": algorithm,
        "record_index": index,
        "source_sample_id": f"{algorithm}/train/{index}",
        "trajectory_length": 4,
        "ratio_percent": (35, 50, 65)[selection_index % 3],
        "reference_source_sample_id": f"{algorithm}/train/0",
    }


def miniature_manifest() -> dict:
    samples = [
        manifest_row(0, "articulation_points", 8),
        manifest_row(1, "articulation_points", 9),
        manifest_row(2, "activity_selector", 8),
    ]
    return {
        "schema_version": FULL_SELECTION_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "revision": SOURCE_REVISION,
            "split": "train",
            "archive_sha256": SOURCE_ARCHIVE_SHA256,
        },
        "full_sample_count": len(samples),
        "selection_policy": "test complete deterministic order",
        "samples": samples,
    }


class FullManifestTests(unittest.TestCase):
    def test_manifest_is_ordered_and_ranges_are_exact(self) -> None:
        manifest = validate_full_manifest(
            miniature_manifest(),
            expected_count=3,
            algorithms=("articulation_points", "activity_selector"),
        )
        start, end, rows = selected_range(manifest, 1, 3)
        self.assertEqual((start, end), (1, 3))
        self.assertEqual([row["selection_index"] for row in rows], [1, 2])

    def test_manifest_rejects_gap_duplicate_and_order_drift(self) -> None:
        for mutate, message in (
            (lambda value: value["samples"][1].update(selection_index=2), "consecutive"),
            (lambda value: value["samples"][1].update(sample_id=value["samples"][0]["sample_id"]), "identity"),
            (lambda value: value["samples"].reverse(), "consecutive"),
        ):
            manifest = miniature_manifest()
            mutate(manifest)
            with self.assertRaisesRegex(ValueError, message):
                validate_full_manifest(
                    manifest,
                    expected_count=3,
                    algorithms=("articulation_points", "activity_selector"),
                )

    def test_range_rejects_gap_outside_manifest(self) -> None:
        manifest = validate_full_manifest(
            miniature_manifest(),
            expected_count=3,
            algorithms=("articulation_points", "activity_selector"),
        )
        with self.assertRaisesRegex(ValueError, "start < end"):
            selected_range(manifest, 2, 2)


class WrongReferenceTests(unittest.TestCase):
    def test_grouped_rows_always_choose_another_algorithm(self) -> None:
        rows = [
            {"sample_id": f"a-{index}", "algorithm": "articulation_points", "reference_source_sample_id": f"a/{index}"}
            for index in range(12)
        ] + [
            {"sample_id": "b-0", "algorithm": "activity_selector", "reference_source_sample_id": "b/0"}
        ]
        plan = wrong_reference_plan(rows)
        self.assertEqual(len(plan), len(rows))
        by_id = {row["sample_id"]: row["algorithm"] for row in rows}
        self.assertTrue(all(item["wrong_algorithm"] != by_id[item["sample_id"]] for item in plan))

    def test_one_algorithm_has_no_fake_ablation(self) -> None:
        rows = [{"sample_id": "a", "algorithm": "articulation_points", "reference_source_sample_id": "a/0"}]
        self.assertEqual(wrong_reference_plan(rows), [])


class NotFound(Exception):
    response = {"Error": {"Code": "404"}}


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict] = {}
        self.put_conditions = []
        self.next_version = 1

    def head_object(self, *, Bucket, Key, ChecksumMode):
        try:
            return dict(self.objects[(Bucket, Key)]["head"])
        except KeyError as error:
            raise NotFound() from error

    def put_object(self, *, Bucket, Key, Body, ContentType, Metadata, ChecksumAlgorithm, IfNoneMatch):
        self.put_conditions.append(IfNoneMatch)
        if (Bucket, Key) in self.objects:
            raise AssertionError("create-only write attempted to overwrite")
        payload = Body.read()
        checksum = base64.b64encode(hashlib.sha256(payload).digest()).decode()
        version = f"v{self.next_version}"
        self.next_version += 1
        self.objects[(Bucket, Key)] = {
            "bytes": payload,
            "head": {
                "ContentLength": len(payload),
                "Metadata": Metadata,
                "ChecksumSHA256": checksum,
                "VersionId": version,
                "ServerSideEncryption": "AES256",
                "ETag": f'"{hashlib.md5(payload).hexdigest()}"',
            },
        }

    def get_object(self, *, Bucket, Key, ChecksumMode):
        item = self.objects[(Bucket, Key)]
        return {
            "Body": io.BytesIO(item["bytes"]),
            "VersionId": item["head"]["VersionId"],
            "ChecksumSHA256": item["head"]["ChecksumSHA256"],
        }


class PublicationTests(unittest.TestCase):
    def test_create_only_publish_and_exact_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample"
            sample.mkdir()
            for index, relative in enumerate(OUTPUT_FILES):
                path = sample / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"payload-{index}".encode())
            client = FakeS3()
            first = publish_sample(client, sample_root=sample, destination_prefix=FINAL_URI)
            second = publish_sample(client, sample_root=sample, destination_prefix=FINAL_URI)
            self.assertFalse(first["resumed"])
            self.assertTrue(second["resumed"])
            self.assertEqual(second["preexisting_object_count"], len(OUTPUT_FILES))
            self.assertEqual(first["objects"], second["objects"])
            self.assertEqual(client.put_conditions, ["*"] * len(OUTPUT_FILES))

    def test_partial_exact_resume_and_drift_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample"
            sample.mkdir()
            for index, relative in enumerate(OUTPUT_FILES):
                path = sample / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"payload-{index}".encode())
            client = FakeS3()
            bucket, prefix = validate_final_prefix(FINAL_URI)
            relative = OUTPUT_FILES[0]
            path = sample / relative
            with path.open("rb") as body:
                client.put_object(
                    Bucket=bucket,
                    Key=f"{prefix}/{sample.name}/{relative}",
                    Body=body,
                    ContentType="video/mp4",
                    Metadata={"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                    ChecksumAlgorithm="SHA256",
                    IfNoneMatch="*",
                )
            output = publish_sample(client, sample_root=sample, destination_prefix=FINAL_URI)
            self.assertTrue(output["resumed"])
            self.assertEqual(output["preexisting_object_count"], 1)
            (sample / relative).write_bytes(b"drift")
            with self.assertRaisesRegex(RuntimeError, "identity differs"):
                publish_sample(client, sample_root=sample, destination_prefix=FINAL_URI)

    def test_divergent_partial_fails_before_adding_missing_objects(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            sample = Path(temporary) / "sample"
            sample.mkdir()
            for index, relative in enumerate(OUTPUT_FILES):
                path = sample / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"payload-{index}".encode())
            client = FakeS3()
            bucket, prefix = validate_final_prefix(FINAL_URI)
            relative = OUTPUT_FILES[-1]
            path = sample / relative
            with path.open("rb") as body:
                client.put_object(
                    Bucket=bucket,
                    Key=f"{prefix}/{sample.name}/{relative}",
                    Body=body,
                    ContentType="image/png",
                    Metadata={"sha256": "0" * 64},
                    ChecksumAlgorithm="SHA256",
                    IfNoneMatch="*",
                )
            with self.assertRaisesRegex(RuntimeError, "identity differs"):
                publish_sample(client, sample_root=sample, destination_prefix=FINAL_URI)
            self.assertEqual(len(client.objects), 1)


if __name__ == "__main__":
    unittest.main()
