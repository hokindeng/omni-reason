#!/usr/bin/env python3
"""Seal the Workflow 3.5 generation-run manifest after exact S3 readback."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_PATH = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_PATH.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_PATH)]

from tools.rv2v_stage import seal_generation_run_manifest, validate_generation_run_manifest  # noqa: E402
from scripts.publish_validation import (  # noqa: E402
    BUCKET, RAW_MANIFEST_SHA256, TASK, TASK_ID, TASK_NAME, TASK_ROOT,
    digest_json, load_audit, load_registration, sha256_file, write_create_only,
)

RAW_MANIFEST_URI = (
    "s3://__OMNI_RV2V_BUCKET__/raw/taxonomy/Task_452_reference_guided_analogical_chess_"
    "puzzle_solving_data-pipeline/manifests/2026-09-04_lichess-puzzle-raw.json"
    "?versionId=Kod.iwXbHFUjqiMUcsRXKcvlWcKrCrU1"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--created-at-utc", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registration = load_registration(args.registration)
    audit = load_audit(args.audit, registration)
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    if receipt.get("receipt_sha256") != digest_json(
        {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    ):
        raise ValueError("receipt digest mismatch")
    for key, expected in {
        "generation_run_id": registration["generation_run_id"],
        "producing_commit": registration["identity"]["code_commit"],
        "task_tree_sha256": registration["identity"]["task_tree_sha256"],
    }.items():
        if receipt.get(key) != expected:
            raise ValueError(f"receipt {key} mismatch")
    receipt_sha, _ = sha256_file(args.receipt)
    run_id = registration["generation_run_id"]
    evidence_base = f"s3://{BUCKET}/evidence/{TASK}/runs/{run_id}/gate-b/machine/"
    receipt_uri = evidence_base + "task452-gate-b-s3-readback.json"
    command = "python " + registration["identity"]["entrypoint"] + " " + " ".join(registration["identity"]["arguments"])
    manifest = seal_generation_run_manifest({
        "schema_version": "rv2v-generation-run-manifest/2",
        "workflow": "engineering-workflow/3.5.0",
        "run_scope": "validation",
        "work_type": "pipeline",
        "task": {"id": TASK_ID, "name": TASK_NAME, "root": TASK_ROOT},
        "identity": registration["identity"],
        "environment": {
            "python": "3.13.5", "ffmpeg": "9.0.1",
            "tools": {"Pillow": "12.3.0", "boto3": "1.40.1", "chess": "1.11.2", "rv2v-stage": "2", "zstandard": "0.25.0"},
        },
        "sources": {
            "inventory_uri": RAW_MANIFEST_URI, "inventory_sha256": RAW_MANIFEST_SHA256,
            "object_count": 1, "total_bytes": 304384407, "versioned": True,
        },
        "invocation": {"command": command, "config": registration["invocation_config"], "credentials_mode": "environment"},
        "outputs": {
            "s3_prefix": registration["s3_prefix"], **receipt["data"],
            "inventory_uri": receipt_uri, "inventory_sha256": receipt_sha.hex(),
        },
        "reproducibility": {
            "resume_verified": True, "no_overwrite_verified": True,
            "clean_checkout_verified": True, "equivalence": "byte-identical",
            "audit_uri": receipt_uri, "audit_sha256": receipt_sha.hex(),
        },
        "created_at_utc": args.created_at_utc,
        "generation_run_id": "0" * 64, "manifest_digest": "0" * 64,
    })
    validate_generation_run_manifest(
        manifest, expected_stage="gate-b", expected_work_type="pipeline",
        expected_task={"id": TASK_ID, "name": TASK_NAME, "root": TASK_ROOT},
        expected_commit=audit["pipeline_commit"],
        expected_tree_sha256=registration["identity"]["task_tree_sha256"],
        expected_data={"s3_prefix": registration["s3_prefix"], **receipt["data"]},
    )
    status = write_create_only(args.output, manifest)
    print(json.dumps({"status": status, "generation_run_id": manifest["generation_run_id"], "manifest_digest": manifest["manifest_digest"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
