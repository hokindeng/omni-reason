#!/usr/bin/env python3
"""Merge nine Task 309 Full audits and verify the exact live Final inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
TASK_ROOT_RELATIVE = TASK_ROOT.relative_to(REPOSITORY_ROOT).as_posix()
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    EXPECTED_CANDIDATES,
    EXPECTED_SAMPLE_FILES,
    FINAL_S3_PREFIX,
    OFFICIAL_VIDEO_ARCHIVES,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.storage import (  # noqa: E402
    canonical_bytes,
    expected_final_keys,
    parse_s3_uri,
    s3_client,
)


FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
WORKFLOW = "engineering-workflow/3.5.0"
ENTRYPOINT = f"{TASK_ROOT_RELATIVE}/scripts/run_full_archive.py"


def load_plan(path: Path) -> dict[str, Any]:
    plan = json.loads(path.read_text(encoding="utf-8"))
    claimed = plan.get("plan_sha256")
    payload = dict(plan)
    payload.pop("plan_sha256", None)
    identity = plan.get("generation_identity")
    generation_config = plan.get("generation_config")
    run_id = plan.get("generation_run_id")
    if (
        plan.get("schema") != "task309-full-execution-plan/1"
        or plan.get("workflow") != WORKFLOW
        or plan.get("status") != "PLANNED"
        or plan.get("task") != {"id": TASK_ID, "name": TASK_NAME}
        or plan.get("sample_count") != EXPECTED_CANDIDATES
        or plan.get("payload_object_count") != EXPECTED_CANDIDATES * 4
        or not isinstance(claimed, str)
        or hashlib.sha256(canonical_bytes(payload)).hexdigest() != claimed
        or not isinstance(identity, dict)
        or set(identity)
        != {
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
        }
        or not isinstance(generation_config, dict)
        or identity.get("config_sha256")
        != hashlib.sha256(canonical_bytes(generation_config)).hexdigest()
        or identity.get("code_commit") != plan.get("generation_commit")
        or identity.get("task_tree_sha256") != plan.get("task_tree_sha256")
        or identity.get("dependency_lock_sha256")
        != plan.get("dependency_lock_sha256")
        or identity.get("source_inventory_sha256")
        != plan.get("raw_source_receipt_sha256")
        or identity.get("entrypoint") != ENTRYPOINT
        or not isinstance(run_id, str)
        or hashlib.sha256(canonical_bytes(identity)).hexdigest() != run_id
    ):
        raise ValueError("Full execution plan is invalid")
    return plan


def load_audit(path: Path) -> dict[str, Any]:
    audit = json.loads(path.read_text(encoding="utf-8"))
    claimed = audit.get("audit_sha256")
    payload = dict(audit)
    payload.pop("audit_sha256", None)
    if (
        audit.get("schema") != "task309-full-archive-audit/1"
        or audit.get("status") != "PASS"
        or not isinstance(claimed, str)
        or hashlib.sha256(canonical_bytes(payload)).hexdigest() != claimed
        or audit.get("payload_object_count") != audit.get("sample_count", -1) * 4
        or audit.get("unique_fingerprint_count") != audit.get("sample_count")
        or audit.get("unique_source_count") != audit.get("sample_count")
        or audit.get("all_objects_full_stream_readback") is not True
        or audit.get("no_overwrite_verified") is not True
    ):
        raise ValueError(f"Full archive audit is invalid: {path}")
    return audit


def live_versions(client: Any, *, bucket: str, prefix: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    versions: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    key_marker = version_marker = None
    while True:
        arguments: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if key_marker is not None:
            arguments["KeyMarker"] = key_marker
        if version_marker is not None:
            arguments["VersionIdMarker"] = version_marker
        page = client.list_object_versions(**arguments)
        versions.extend(page.get("Versions", []))
        markers.extend(page.get("DeleteMarkers", []))
        if not page.get("IsTruncated"):
            return versions, markers
        key_marker = page.get("NextKeyMarker")
        version_marker = page.get("NextVersionIdMarker")


def incomplete_uploads(client: Any, *, bucket: str, prefix: str) -> list[dict[str, Any]]:
    uploads: list[dict[str, Any]] = []
    key_marker = upload_id_marker = None
    while True:
        arguments: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
        if key_marker is not None:
            arguments["KeyMarker"] = key_marker
        if upload_id_marker is not None:
            arguments["UploadIdMarker"] = upload_id_marker
        page = client.list_multipart_uploads(**arguments)
        uploads.extend(page.get("Uploads", []))
        if not page.get("IsTruncated"):
            return uploads
        key_marker = page.get("NextKeyMarker")
        upload_id_marker = page.get("NextUploadIdMarker")


def write_exact(path: Path, document: dict[str, Any]) -> None:
    payload = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    if path.exists() and path.read_bytes() != payload:
        raise FileExistsError(f"Refusing to overwrite a different merged audit: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--archive-audit", type=Path, action="append", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--apply", action="store_true", help="verify the live versioned S3 inventory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not FULL_SHA.fullmatch(args.expected_commit):
        raise ValueError("expected-commit must be a full lowercase Git SHA")
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if commit != args.expected_commit:
        raise ValueError("Clean checkout HEAD differs from expected-commit")
    if subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "merge-base", "--is-ancestor", commit, "origin/dev"]
    ).returncode != 0:
        raise ValueError("Pipeline Full generation commit is not contained in origin/dev")
    plan = load_plan(args.execution_plan.resolve())
    if plan["generation_commit"] != commit:
        raise ValueError("Full plan generation commit differs from clean HEAD")
    audits = [load_audit(path.resolve()) for path in args.archive_audit]
    by_archive = {item["archive_name"]: item for item in audits}
    if len(by_archive) != len(audits) or set(by_archive) != set(OFFICIAL_VIDEO_ARCHIVES):
        raise ValueError("Archive audit set is incomplete or duplicated")
    archive_plan_by_name = {
        item["archive_name"]: item for item in plan.get("archives", [])
    }
    if set(archive_plan_by_name) != set(OFFICIAL_VIDEO_ARCHIVES):
        raise ValueError("Full plan archive set is incomplete")
    for audit in audits:
        for field, expected in {
            "generation_run_id": plan["generation_run_id"],
            "generation_commit": commit,
            "task_tree_sha256": plan["task_tree_sha256"],
            "dependency_lock_sha256": plan["dependency_lock_sha256"],
            "raw_source_receipt_sha256": plan["raw_source_receipt_sha256"],
            "candidate_inventory_sha256": plan["candidate_inventory_sha256"],
            "execution_plan_sha256": plan["plan_sha256"],
            "canonical_final_prefix": FINAL_S3_PREFIX + "/",
        }.items():
            if audit.get(field) != expected:
                raise ValueError(f"Archive audit differs from Full plan on {field}")
        archive_plan = archive_plan_by_name[audit["archive_name"]]
        if (
            audit.get("archive_sha256") != archive_plan["archive_sha256"]
            or audit.get("archive_manifest_sha256")
            != archive_plan["archive_manifest_sha256"]
            or audit.get("sample_count") != archive_plan["sample_count"]
            or hashlib.sha256(canonical_bytes(audit.get("sample_ids"))).hexdigest()
            != archive_plan["sample_ids_sha256"]
            or hashlib.sha256(
                canonical_bytes(
                    [item["ordinal"] for item in audit.get("sample_receipts", [])]
                )
            ).hexdigest()
            != archive_plan["candidate_ordinals_sha256"]
        ):
            raise ValueError("Archive audit assignment differs from the Full plan")

    sample_receipts = sorted(
        (item for audit in audits for item in audit["sample_receipts"]),
        key=lambda item: item["ordinal"],
    )
    expected_ids = [
        f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        for ordinal in range(EXPECTED_CANDIDATES)
    ]
    if (
        [item["ordinal"] for item in sample_receipts] != list(range(EXPECTED_CANDIDATES))
        or [item["sample_id"] for item in sample_receipts] != expected_ids
        or len({item["sample_fingerprint"] for item in sample_receipts})
        != EXPECTED_CANDIDATES
        or len({item["source_sample_id"] for item in sample_receipts})
        != EXPECTED_CANDIDATES
    ):
        raise ValueError("Full sample receipt set is incomplete, duplicated, or non-canonical")
    objects = sorted(
        (item for audit in audits for item in audit["objects"]),
        key=lambda item: item["key"],
    )
    expected_keys = expected_final_keys(expected_ids)
    if (
        len(objects) != EXPECTED_CANDIDATES * 4
        or {item["key"] for item in objects} != expected_keys
        or len({item["key"] for item in objects}) != len(objects)
        or any(item.get("full_stream_readback_status") != "PASS" for item in objects)
    ):
        raise ValueError("Full object receipt set is incomplete or invalid")
    local_inventory_sha256 = hashlib.sha256(canonical_bytes(objects)).hexdigest()
    live_inventory_sha256 = None
    if args.apply:
        client = s3_client(args.aws_profile)
        bucket, prefix = parse_s3_uri(FINAL_S3_PREFIX)
        prefix += "/"
        if client.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
            raise ValueError("Final bucket versioning is not enabled")
        versions, markers = live_versions(client, bucket=bucket, prefix=prefix)
        uploads = incomplete_uploads(client, bucket=bucket, prefix=prefix)
        if markers or uploads or len(versions) != len(objects):
            raise ValueError("Live Final has delete markers, multipart uploads, or count drift")
        live_by_key: dict[str, dict[str, Any]] = {}
        for item in versions:
            if item["Key"] in live_by_key or not item.get("IsLatest"):
                raise ValueError("Live Final has multiple or non-current object versions")
            live_by_key[item["Key"]] = item
        if set(live_by_key) != expected_keys:
            raise ValueError("Live Final key set differs from the complete Full plan")
        for record in objects:
            live = live_by_key[record["key"]]
            if (
                live["VersionId"] != record["version_id"]
                or live["Size"] != record["bytes"]
            ):
                raise ValueError(f"Live Final identity differs: {record['key']}")
        live_inventory_sha256 = hashlib.sha256(
            canonical_bytes(
                [
                    {
                        "key": key,
                        "version_id": live_by_key[key]["VersionId"],
                        "bytes": live_by_key[key]["Size"],
                    }
                    for key in sorted(live_by_key)
                ]
            )
        ).hexdigest()
    merged: dict[str, Any] = {
        "schema": "task309-full-merged-audit/1",
        "status": "PASS" if args.apply else "LOCAL_AUDITS_PASS",
        "live_s3_verified": args.apply,
        "generation_run_id": plan["generation_run_id"],
        "generation_commit": commit,
        "task_tree_sha256": plan["task_tree_sha256"],
        "dependency_lock_sha256": plan["dependency_lock_sha256"],
        "raw_source_receipt_sha256": plan["raw_source_receipt_sha256"],
        "candidate_inventory_sha256": plan["candidate_inventory_sha256"],
        "execution_plan_sha256": plan["plan_sha256"],
        "canonical_final_prefix": FINAL_S3_PREFIX + "/",
        "archive_count": len(audits),
        "archive_audit_sha256": [
            by_archive[name]["audit_sha256"] for name in sorted(by_archive)
        ],
        "sample_count": len(sample_receipts),
        "payload_object_count": len(objects),
        "payload_bytes": sum(item["bytes"] for item in objects),
        "unique_fingerprint_count": len(
            {item["sample_fingerprint"] for item in sample_receipts}
        ),
        "unique_source_count": len(
            {item["source_sample_id"] for item in sample_receipts}
        ),
        "sample_ids": expected_ids,
        "local_object_inventory_sha256": local_inventory_sha256,
        "live_version_inventory_sha256": live_inventory_sha256,
        "all_objects_full_stream_readback": True,
        "no_overwrite_verified": True,
        "objects": objects,
    }
    merged["audit_sha256"] = hashlib.sha256(canonical_bytes(merged)).hexdigest()
    write_exact(args.output.resolve(), merged)
    print(
        json.dumps(
            {
                "status": merged["status"],
                "generation_run_id": merged["generation_run_id"],
                "sample_count": merged["sample_count"],
                "payload_object_count": merged["payload_object_count"],
                "payload_bytes": merged["payload_bytes"],
                "audit_sha256": merged["audit_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
