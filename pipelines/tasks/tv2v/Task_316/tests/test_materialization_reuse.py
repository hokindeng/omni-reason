"""Tests for exact reuse of already-hashed RGB materialization."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = TASK_ROOT / "scripts" / "verify_materialization_reuse.py"
SPEC = importlib.util.spec_from_file_location("verify_materialization_reuse", SCRIPT_PATH)
REUSE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REUSE)


def make_plan():
    name = "session/camera/video.mp4"
    sidecar = "session/camera/video.txt"
    value = {
        "schema": "task316-gigahands-full-materialization-plan/2",
        "source_unit_count": 1,
        "source_units": [
            {
                "selected_rgb": {
                    "archive_index": 0,
                    "member": name,
                    "size": 5,
                    "mtime": 10,
                    "sidecar_archive_index": 0,
                    "sidecar_member": sidecar,
                    "sidecar_size": 4,
                    "sidecar_mtime": 11,
                }
            }
        ],
        "member_list_receipts": {
            "rgb_archive_0.members.txt": {
                "count": 2,
                "digest": REUSE.digest(sorted([name, sidecar])),
            }
        },
    }
    value["plan_digest"] = REUSE.digest(value)
    return value


class MaterializationReuseTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.archive = self.root / "rgb_archive_0"
        video = self.archive / "session/camera/video.mp4"
        sidecar = self.archive / "session/camera/video.txt"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"video")
        sidecar.write_bytes(b"text")
        records = [
            {"name": "session/camera/video.mp4", "size": 5, "mtime": 10, "sha256": REUSE.file_sha256(video)},
            {"name": "session/camera/video.txt", "size": 4, "mtime": 11, "sha256": REUSE.file_sha256(sidecar)},
        ]
        receipt = {
            "schema": REUSE.RECEIPT_SCHEMA,
            "selection": {"plan_digest": "old-plan"},
            "url": "https://example.test/archive.tar.gz",
            "compressed_observed_bytes": 100,
            "compressed_observed_sha256": "a" * 64,
            "archive_member_count": 2,
            "selected_member_count": 2,
            "selected_payload_bytes": 9,
            "selected_members": records,
        }
        receipt["receipt_digest"] = REUSE.digest(receipt)
        (self.archive / "extraction_receipt.json").write_text(json.dumps(receipt))

    def tearDown(self):
        self.temporary.cleanup()

    def test_rehashes_and_rebinds_equivalent_materialization(self):
        result = REUSE.verify_reuse(make_plan(), 0, self.root)
        self.assertEqual(result["verified_member_count"], 2)
        self.assertEqual(result["verified_payload_bytes"], 9)
        self.assertEqual(result["prior_extraction_receipt"]["selection"]["plan_digest"], "old-plan")

    def test_rejects_on_disk_hash_change(self):
        (self.archive / "session/camera/video.mp4").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            REUSE.verify_reuse(make_plan(), 0, self.root)


if __name__ == "__main__":
    unittest.main()
