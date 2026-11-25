from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import RAW_S3_PREFIX
from src.pipeline.publish import parse_prefix
from src.pipeline.raw_inventory import (
    EXPECTED,
    load_raw_inventory,
    verify_inventory_publication,
)
from src.pipeline.runtime import require_pinned_runtime
from src.pipeline.source import eligible_window_starts
from scripts import ingest_raw


class ContractTests(unittest.TestCase):
    def test_formal_runtime_rejects_dependency_drift(self) -> None:
        with patch(
            "src.pipeline.runtime.importlib.metadata.version",
            return_value="unexpected",
        ):
            with self.assertRaisesRegex(RuntimeError, "formal runtime differs"):
                require_pinned_runtime()

    def test_exact_version_readback_retries_a_broken_range(self) -> None:
        payload = b"immutable-raw-version" * 100

        class Body:
            def __init__(self, data: bytes, *, fail: bool = False):
                self.data = data
                self.fail = fail

            def read(self) -> bytes:
                if self.fail:
                    raise ConnectionResetError("simulated reset")
                return self.data

            def close(self) -> None:
                return None

        class Client:
            calls = 0

            def get_object(self, **request):
                self.calls += 1
                self.last_range = request["Range"]
                return {"Body": Body(payload, fail=self.calls == 1)}

        client = Client()
        original_sleep = ingest_raw.time.sleep
        ingest_raw.time.sleep = lambda _: None
        try:
            observed = ingest_raw._readback_sha256(
                client,
                {"Bucket": "bucket", "Key": "key", "VersionId": "version"},
                len(payload),
            )
        finally:
            ingest_raw.time.sleep = original_sleep
        self.assertEqual(observed, hashlib.sha256(payload).hexdigest())
        self.assertEqual(client.calls, 2)
        self.assertEqual(client.last_range, f"bytes=0-{len(payload) - 1}")

    def test_unannotated_source_tail_is_ineligible(self) -> None:
        starts = eligible_window_starts(
            sequence_id="M0207",
            frame_count=885,
            annotation_bounds=(1, 571),
        )
        self.assertEqual(len(starts), 14)
        self.assertEqual(starts[-1], 491)
        self.assertEqual(starts[-1] + 80, 571)
        self.assertNotIn(601, starts)

    def test_noninitial_or_overrunning_annotation_coverage_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not begin at frame 1"):
            eligible_window_starts(
                sequence_id="M0001",
                frame_count=200,
                annotation_bounds=(2, 200),
            )
        with self.assertRaisesRegex(ValueError, "exceeds source frames"):
            eligible_window_starts(
                sequence_id="M0001",
                frame_count=200,
                annotation_bounds=(1, 201),
            )

    def test_validation_prefix_is_task_and_run_scoped(self) -> None:
        run_id = "a" * 64
        uri = (
            "s3://__OMNI_RV2V_BUCKET__/validation/Task_364_aerial_vehicle_trajectory_overlay/"
            f"runs/{run_id}/gate-b/"
        )
        key = (
            "validation/Task_364_aerial_vehicle_trajectory_overlay/"
            f"runs/{run_id}/gate-b/"
        )
        self.assertEqual(parse_prefix(uri), ("__OMNI_RV2V_BUCKET__", key, run_id))
        with self.assertRaises(ValueError):
            parse_prefix(
                "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
                "Task_364_aerial_vehicle_trajectory_overlay/"
            )

    def test_raw_inventory_requires_exact_roles_and_tags(self) -> None:
        bucket_and_prefix = RAW_S3_PREFIX.removeprefix("s3://")
        bucket, prefix = bucket_and_prefix.split("/", 1)
        objects = []
        for role, filename in EXPECTED.items():
            objects.append(
                {
                    "role": role,
                    "filename": filename,
                    "bucket": bucket,
                    "key": f"{prefix}archives/{filename}",
                    "version_id": f"version-{role}",
                    "etag": f"etag-{role}",
                    "bytes": 1,
                    "sha256": "0" * 64,
                    "readback_sha256": "0" * 64,
                    "server_side_encryption": "AES256",
                    "tags": {
                        "Owner": "task-owner",
                        "Task": "Task_364",
                        "Stage": "Raw",
                    },
                }
            )
        inventory = {
            "schema": "task364-raw-s3-inventory/1",
            "task_id": "Task_364",
            "s3_prefix": RAW_S3_PREFIX,
            "objects": objects,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "inventory.json"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            self.assertEqual(load_raw_inventory(path)["objects"], objects)
            objects[0]["tags"]["Owner"] = "wrong"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_raw_inventory(path)

    def test_raw_inventory_publication_requires_version_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inventory = root / "inventory.json"
            inventory.write_text("{}\n", encoding="utf-8")
            digest = hashlib.sha256(inventory.read_bytes()).hexdigest()
            publication = root / "publication.json"
            publication.write_text(
                json.dumps(
                    {
                        "schema": "task364-raw-inventory-publication/1",
                        "inventory_sha256": digest,
                        "readback_sha256": digest,
                        "inventory_bytes": len(inventory.read_bytes()),
                        "server_side_encryption": "AES256",
                        "version_id": "",
                        "tags": {
                            "Owner": "task-owner",
                            "Task": "Task_364",
                            "Stage": "Raw",
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "VersionId missing"):
                verify_inventory_publication(publication, inventory, client=object())


if __name__ == "__main__":
    unittest.main()
