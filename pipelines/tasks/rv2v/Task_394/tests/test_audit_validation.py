from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "task394_audit_validation", TASK_ROOT / "scripts" / "audit_validation.py"
)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class AuditValidationTests(unittest.TestCase):
    def _report(self) -> dict:
        sample_ids = [f"sample-{index}" for index in range(8)]
        report = {
            "schema_version": AUDIT.SCHEMA,
            "status": "formal-validation",
            "task": {
                "id": "Task_394",
                "name": "synchronized_stereo_rgb_to_disparity_visualization",
                "modality": "rv2v",
                "work_type": "pipeline",
            },
            "producing_commit": "a" * 40,
            "task_tree_sha256": "b" * 64,
            "source": {},
            "selection": {"selection_sha256": "d" * 64},
            "environment": {},
            "data": {
                "sample_count": 8,
                "core_object_count": 32,
                "reference_object_count": 8,
                "payload_object_count": 40,
                "payload_bytes": 123,
            },
            "coverage": [],
            "samples": [
                {"sample_id": sample_id, "files": {}}
                for sample_id in sample_ids
            ],
            "automated_checks": [],
            "validation_run_id": "",
            "audit_sha256": "",
        }
        report["validation_run_id"] = AUDIT.validation_run_id(report)
        report["audit_sha256"] = AUDIT.digest_json(
            {key: value for key, value in report.items() if key != "audit_sha256"}
        )
        return report

    def test_validate_audit_rejects_scale_drift(self) -> None:
        report = self._report()
        AUDIT.validate_audit(report)
        report["data"]["payload_object_count"] = 39
        with self.assertRaisesRegex(ValueError, "object counts"):
            AUDIT.validate_audit(report)

    def test_create_only_is_idempotent_and_rejects_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.json"
            payload = json.dumps(self._report(), sort_keys=True).encode()
            self.assertEqual(AUDIT.create_only(path, payload), "written")
            self.assertEqual(AUDIT.create_only(path, payload), "verified-existing")
            with self.assertRaises(FileExistsError):
                AUDIT.create_only(path, payload + b"\n")


if __name__ == "__main__":
    unittest.main()
