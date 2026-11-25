#!/usr/bin/env python3
"""Seal the formal EC2 machine-complete receipt after all checks pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(TASK_ROOT), str(REPOSITORY_ROOT)]

from src.pipeline.contract import TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.identity import canonical_digest, write_json_create_only  # noqa: E402


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipts = args.work_root / "receipts"
    run = load(receipts / "run-preparation.json")
    audit = load(receipts / "independent-audit.json")
    reproduction = load(receipts / "reproduction.json")
    publication = load(receipts / "s3-validation-publication.json")
    readback = load(receipts / "s3-independent-readback.json")
    role_swap = load(receipts / "role-swap-audit.json")
    contract = load(TASK_ROOT / "design/gate-b-contract-v4.json")
    if (
        run["producing_commit"] != args.expected_commit
        or audit["status"] != "PASS"
        or reproduction["status"] != "PASS"
        or publication["status"] != "PASS"
        or readback["status"] != "PASS"
        or publication["run_id"] != run["generation_run_id"]
        or publication["object_count"] != 40
        or role_swap["status"] != "PASS"
        or role_swap["producing_commit"] != args.expected_commit
        or role_swap["previous_commit"] != contract["role_revision"]["previous_producing_commit"]
        or role_swap["sample_count"] != 8
    ):
        raise ValueError("formal Gate B receipts do not reconcile")
    required = [
        "roster-preflight.json", "generation.json", "resume-generation.json",
        "independent-audit.json", "reproduction-generation.json", "reproduction.json",
        "local-collision.exit-code", "s3-validation-publication.json",
        "s3-collision.exit-code", "s3-independent-readback.json", "ffmpeg-tools.sha256",
        "role-swap-audit.json",
    ]
    artifact_sha256 = {}
    for name in required:
        path = receipts / name
        if not path.is_file():
            raise FileNotFoundError(path)
        artifact_sha256[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if (receipts / "local-collision.exit-code").read_text().strip() == "0":
        raise ValueError("local collision probe did not fail closed")
    if (receipts / "s3-collision.exit-code").read_text().strip() == "0":
        raise ValueError("S3 collision probe did not fail closed")
    report = {
        "schema": "eventkitchen-gate-b-worker-completion/1",
        "status": "MACHINE_COMPLETE",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "producing_commit": args.expected_commit,
        "generation_run_id": run["generation_run_id"],
        "instance_id": args.instance_id,
        "validation_prefix": run["validation_prefix"],
        "sample_count": 8,
        "payload_object_count": 40,
        "audit_digest": audit["audit_digest"],
        "reproduction_receipt_digest": reproduction["receipt_digest"],
        "s3_publication_receipt_digest": publication["receipt_digest"],
        "s3_readback_receipt_digest": readback["receipt_digest"],
        "role_swap_receipt_digest": role_swap["receipt_digest"],
        "artifact_sha256": artifact_sha256,
    }
    report["receipt_digest"] = canonical_digest(report)
    write_json_create_only(args.output, report)
    print(report["receipt_digest"])


if __name__ == "__main__":
    main()
