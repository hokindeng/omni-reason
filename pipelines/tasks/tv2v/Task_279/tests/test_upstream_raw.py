from __future__ import annotations

import copy
import base64
import hashlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.upstream_full_plan import (  # noqa: E402
    canonical_sha256,
    validate_upstream_raw_transfer_plan,
)
from src.pipeline.multitask_full import (  # noqa: E402
    candidate_from_plan_row,
    load_bound_full_inputs,
)
from src.pipeline.upstream_raw import stage_one, validate_upstream_raw_inventory  # noqa: E402


FULL_PLAN_PATH = TASK_ROOT / "verification/upstream-full-plan-v08.json"
TRANSFER_PLAN_PATH = TASK_ROOT / "verification/upstream-raw-transfer-plan-v08.json"


class UpstreamRawContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.full_plan = json.loads(FULL_PLAN_PATH.read_text(encoding="utf-8"))
        cls.transfer_plan = json.loads(TRANSFER_PLAN_PATH.read_text(encoding="utf-8"))

    def test_reviewed_transfer_plan_is_complete_and_uncapped(self) -> None:
        validate_upstream_raw_transfer_plan(
            self.transfer_plan,
            full_plan=self.full_plan,
        )
        self.assertEqual(self.transfer_plan["trajectory_count"], 7_104)
        self.assertEqual(self.transfer_plan["annotation_count"], 50)
        self.assertEqual(self.transfer_plan["object_count"], 7_154)
        self.assertEqual(self.transfer_plan["trajectory_bytes"], 4_031_497_884_572)
        self.assertIsNone(self.transfer_plan["transfer"]["sample_limit"])
        annotations = [
            item
            for item in self.transfer_plan["objects"]
            if item["role"] == "official_sidecar_annotation"
        ]
        self.assertTrue(
            all(item["relative_path"].startswith("_annotations/") for item in annotations)
        )

    def test_transfer_plan_rejects_one_missing_source(self) -> None:
        value = copy.deepcopy(self.transfer_plan)
        value["objects"].pop()
        value["object_count"] -= 1
        value["object_index_sha256"] = canonical_sha256(value["objects"])
        value.pop("raw_transfer_plan_sha256")
        value["raw_transfer_plan_sha256"] = canonical_sha256(value)
        with self.assertRaisesRegex(ValueError, "violates v0.8"):
            validate_upstream_raw_transfer_plan(value, full_plan=self.full_plan)

    def test_inventory_must_bind_every_reviewed_object_and_version(self) -> None:
        inventory = self._complete_inventory()
        validate_upstream_raw_inventory(
            inventory,
            transfer_plan=self.transfer_plan,
            full_plan=self.full_plan,
        )
        inventory["objects"][0]["version_id"] = ""
        inventory.pop("raw_inventory_sha256")
        inventory["raw_inventory_sha256"] = canonical_sha256(inventory)
        with self.assertRaisesRegex(ValueError, "VersionId"):
            validate_upstream_raw_inventory(
                inventory,
                transfer_plan=self.transfer_plan,
                full_plan=self.full_plan,
            )

    def test_full_loader_accepts_reviewed_nested_revision_bindings(self) -> None:
        inventory = self._complete_inventory()
        with tempfile.TemporaryDirectory() as directory:
            inventory_path = Path(directory) / "raw-inventory.json"
            inventory_path.write_text(
                json.dumps(inventory, ensure_ascii=False),
                encoding="utf-8",
            )
            plan, loaded_inventory = load_bound_full_inputs(
                full_plan_path=FULL_PLAN_PATH,
                raw_transfer_plan_path=TRANSFER_PLAN_PATH,
                raw_inventory_path=inventory_path,
            )
        self.assertEqual(
            plan["source"]["revision"],
            self.transfer_plan["source_revision"],
        )
        self.assertEqual(
            plan["annotations"]["revision"],
            self.transfer_plan["annotation_revision"],
        )
        self.assertEqual(
            loaded_inventory["raw_inventory_sha256"],
            inventory["raw_inventory_sha256"],
        )

    def test_full_candidate_reproof_accepts_canonical_plan_boundary(self) -> None:
        row = self.full_plan["candidates"][0]
        self.assertNotIn("annotation_boundary_sampled_index", row)
        candidate = SimpleNamespace(
            sample_id=row["sample_id"],
            source_fps=row["source_fps"],
            trajectory_length=row["trajectory_length"],
            split_sampled=row["semantic_segment_sampled_range"][0],
            segment_sampled_range=tuple(row["semantic_segment_sampled_range"]),
            input_raw_range=tuple(row["input_source_raw_range"]),
            target_raw_range=tuple(row["target_source_raw_range"]),
            state_raw_index=row["state_raw_index"],
        )
        with patch(
            "src.pipeline.multitask_full.load_candidate",
            return_value=candidate,
        ):
            observed = candidate_from_plan_row(
                row,
                annotation_path=Path("unused-by-mock.json"),
            )
        self.assertIs(observed, candidate)

    def _complete_inventory(self) -> dict[str, object]:
        rows = []
        for index, item in enumerate(self.transfer_plan["objects"]):
            rows.append(
                {
                    **{key: value for key, value in item.items() if key != "source_url"},
                    "version_id": f"version-{index}",
                    "etag": f"etag-{index}",
                    "last_modified": "2026-08-22T00:00:00+00:00",
                }
            )
        inventory = {
            "schema_version": "task279-upstream-full-raw-inventory/1",
            "task": dict(self.full_plan["task"]),
            "bucket": "__OMNI_TV2V_BUCKET__",
            "raw_prefix": self.transfer_plan["raw_prefix"],
            "source_repository": self.transfer_plan["source_repository"],
            "source_revision": self.transfer_plan["source_revision"],
            "annotation_repository": self.transfer_plan["annotation_repository"],
            "annotation_revision": self.transfer_plan["annotation_revision"],
            "upstream_full_plan_sha256": self.full_plan["full_plan_sha256"],
            "raw_transfer_plan_sha256": self.transfer_plan["raw_transfer_plan_sha256"],
            "object_count": 7_154,
            "trajectory_count": 7_104,
            "annotation_count": 50,
            "total_bytes": self.transfer_plan["total_bytes"],
            "objects": rows,
            "read_only_snapshot": True,
            "full_exact_version_readback": True,
            "valid": True,
        }
        inventory["raw_inventory_sha256"] = canonical_sha256(inventory)
        return inventory

    def test_stage_one_conditionally_creates_then_exactly_resumes(self) -> None:
        payload = b"complete-upstream-raw-test"
        sha256 = hashlib.sha256(payload).hexdigest()
        item = {
            "role": "official_sidecar_annotation",
            "repository": "X-Humanoid/RoboMIND2.0",
            "revision": "75a95b8ac4c4cdf8ea1e846d72761e6de92f199c",
            "task_family": "fixture",
            "upstream_relative_path": "annotation/mobile_manipulation/fixture.json",
            "relative_path": "_annotations/X-Humanoid/RoboMIND2.0/75a95b8ac4c4cdf8ea1e846d72761e6de92f199c/mobile_manipulation/fixture.json",
            "source_url": "https://www.modelscope.cn/datasets/fixture/resolve/revision/fixture.json",
            "s3_key": "raw/taxonomy/Task_279_multiview_state_conditioned_robot_operation_continuation_data-pipeline/fixture.json",
            "s3_uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_279_multiview_state_conditioned_robot_operation_continuation_data-pipeline/fixture.json",
            "size_bytes": len(payload),
            "sha256": sha256,
            "content_type": "application/json",
        }

        class Missing(Exception):
            response = {
                "Error": {"Code": "404"},
                "ResponseMetadata": {"HTTPStatusCode": 404},
            }

        class HttpResponse:
            status_code = 200
            headers = {"Content-Length": str(len(payload))}

            def iter_content(self, *, chunk_size: int):
                self.assert_chunk = chunk_size
                yield payload

            def close(self):
                return None

        class HttpSession:
            def get(self, *args, **kwargs):
                return HttpResponse()

        class S3Client:
            def __init__(self):
                self.body = None
                self.put_count = 0

            def head_object(self, **kwargs):
                if self.body is None:
                    raise Missing()
                return {
                    "ContentLength": len(self.body),
                    "Metadata": {"sha256": sha256},
                    "ContentType": "application/json",
                    "ServerSideEncryption": "AES256",
                    "ChecksumSHA256": base64.b64encode(bytes.fromhex(sha256)).decode(),
                    "VersionId": "version-1",
                    "ETag": '"etag-1"',
                    "LastModified": datetime(2026, 8, 22, tzinfo=timezone.utc),
                }

            def put_object(self, **kwargs):
                self.put_count += 1
                self.body = kwargs["Body"].read()
                self.assert_if_none_match = kwargs["IfNoneMatch"]
                return {"VersionId": "version-1"}

            def get_object(self, **kwargs):
                return {
                    "VersionId": "version-1",
                    "ContentLength": len(self.body),
                    "ChecksumSHA256": base64.b64encode(bytes.fromhex(sha256)).decode(),
                    "Body": io.BytesIO(self.body),
                }

        client = S3Client()
        with tempfile.TemporaryDirectory() as directory:
            first = stage_one(client, HttpSession(), item, Path(directory))
            second = stage_one(client, HttpSession(), item, Path(directory))
        self.assertEqual(client.put_count, 1)
        self.assertEqual(client.assert_if_none_match, "*")
        self.assertEqual(first, second)
        self.assertEqual(first["version_id"], "version-1")


if __name__ == "__main__":
    unittest.main()
