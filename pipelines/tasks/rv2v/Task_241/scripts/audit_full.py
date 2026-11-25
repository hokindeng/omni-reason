#!/usr/bin/env python3
"""Audit complete Task 241 Final receipts, objects, versions, and resume identity."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_FULL_UNITS,
    FINAL_URI,
    FULL_AUDIT_SCHEMA,
    FULL_PUBLICATION_RECEIPT_SCHEMA,
    FULL_VERSION_INVENTORY_SCHEMA,
)
from src.pipeline.full import OUTPUT_FILES, expected_payload_relatives, load_full_manifest, sha256_file  # noqa: E402
from src.pipeline.publication import parse_s3_uri  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_receipts(paths: list[Path], manifest_sha: str) -> list[dict[str, Any]]:
    receipts = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    for receipt in receipts:
        if (
            receipt.get("schema_version") != FULL_PUBLICATION_RECEIPT_SCHEMA
            or receipt.get("destination_prefix", "").rstrip("/") != FINAL_URI.rstrip("/")
            or receipt.get("full_manifest_sha256") != manifest_sha
            or not isinstance(receipt.get("empty_version_audit_sha256"), str)
        ):
            raise ValueError("publication receipt identity differs")
    return receipts


def receipt_samples(receipts: list[dict[str, Any]], expected_count: int) -> dict[str, dict[str, Any]]:
    ranges = sorted((row["range_start"], row["range_end"]) for row in receipts)
    cursor = 0
    for start, end in ranges:
        if start != cursor or not start < end:
            raise ValueError("publication receipt ranges contain a gap or overlap")
        cursor = end
    if cursor != expected_count:
        raise ValueError("publication receipt ranges do not cover complete Full")
    samples: dict[str, dict[str, Any]] = {}
    for receipt in receipts:
        if receipt.get("sample_count") != receipt["range_end"] - receipt["range_start"]:
            raise ValueError("publication receipt range count differs")
        for sample in receipt.get("samples", []):
            if sample["sample_id"] in samples:
                raise ValueError("publication receipts contain duplicate sample")
            samples[sample["sample_id"]] = sample
    if len(samples) != expected_count:
        raise ValueError("publication receipt sample count differs")
    return samples


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-manifest", type=Path, required=True)
    parser.add_argument("--generation-receipt", type=Path, action="append", required=True)
    parser.add_argument("--resume-receipt", type=Path, action="append", required=True)
    parser.add_argument("--version-audit", type=Path, required=True)
    parser.add_argument("--empty-version-audit", type=Path, required=True)
    parser.add_argument("--machine-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = load_full_manifest(args.full_manifest)
    expected_count = len(manifest["samples"])
    if expected_count != EXPECTED_FULL_UNITS:
        raise ValueError("Full manifest count differs from frozen contract")
    manifest_sha = sha256_file(args.full_manifest)
    empty_version_audit = json.loads(args.empty_version_audit.read_text(encoding="utf-8"))
    if (
        empty_version_audit.get("schema_version") != FULL_VERSION_INVENTORY_SCHEMA
        or empty_version_audit.get("prefix", "").rstrip("/") != FINAL_URI.rstrip("/")
        or empty_version_audit.get("all_version_count") != 0
        or empty_version_audit.get("latest_version_count") != 0
        or empty_version_audit.get("deletion_marker_count") != 0
        or empty_version_audit.get("verified_by")
        != "independent-read-only-list-object-versions"
    ):
        raise ValueError("canonical Final preflight is not empty version history")
    empty_version_audit_sha = sha256_file(args.empty_version_audit)
    initial = receipt_samples(load_receipts(args.generation_receipt, manifest_sha), expected_count)
    resumed = receipt_samples(load_receipts(args.resume_receipt, manifest_sha), expected_count)
    expected_ids = [row["sample_id"] for row in manifest["samples"]]
    if set(initial) != set(expected_ids) or set(resumed) != set(expected_ids):
        raise ValueError("publication receipt sample set differs from Full manifest")

    machine_audit = json.loads(args.machine_audit.read_text(encoding="utf-8"))
    if (
        machine_audit.get("schema") != "task241-rv2v-validation-audit/1"
        or machine_audit.get("valid") is not True
        or machine_audit.get("sample_count") != expected_count
        or machine_audit.get("algorithm_count") != 30
        or machine_audit.get("full_manifest_sha256") != manifest_sha
    ):
        raise ValueError("complete Full machine audit identity differs")
    audited_samples = {
        row["sample_id"]: row
        for row in machine_audit.get("samples", [])
    }
    if len(audited_samples) != expected_count or set(audited_samples) != set(expected_ids):
        raise ValueError("complete Full machine audit sample set differs")

    expected_objects: dict[str, dict[str, Any]] = {}
    for sample_id in expected_ids:
        left, right = initial[sample_id], resumed[sample_id]
        if not right.get("resumed") or right.get("preexisting_object_count") != len(OUTPUT_FILES):
            raise ValueError(f"second publication did not completely resume: {sample_id}")
        if left["sample_fingerprint"] != right["sample_fingerprint"]:
            raise ValueError(f"sample fingerprint differs on resume: {sample_id}")
        if audited_samples[sample_id].get("sample_fingerprint") != left["sample_fingerprint"]:
            raise ValueError(f"machine-audited sample fingerprint differs: {sample_id}")
        left_objects = {row["relative"]: row for row in left["objects"]}
        right_objects = {row["relative"]: row for row in right["objects"]}
        expected_relatives = {f"{sample_id}/{relative}" for relative in OUTPUT_FILES}
        if set(left_objects) != expected_relatives or set(right_objects) != expected_relatives:
            raise ValueError(f"sample payload inventory differs: {sample_id}")
        for relative in expected_relatives:
            fields = ("bytes", "sha256", "etag", "checksum_sha256", "version_id")
            if any(left_objects[relative][field] != right_objects[relative][field] for field in fields):
                raise ValueError(f"Final object changed on resume: {relative}")
            expected_objects[relative] = left_objects[relative]
    if set(expected_objects) != expected_payload_relatives(expected_ids):
        raise ValueError("Final receipt object set is incomplete")

    import boto3

    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    client = session.client("s3")
    bucket, prefix = parse_s3_uri(FINAL_URI)
    listed: dict[str, int] = {}
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix + "/"):
        for item in page.get("Contents", []):
            listed[item["Key"][len(prefix) + 1 :]] = item["Size"]
    if set(listed) != set(expected_objects):
        raise ValueError("canonical Final object set differs from receipts")
    if any(listed[key] != expected_objects[key]["bytes"] for key in listed):
        raise ValueError("canonical Final listed byte size differs")

    version_report = json.loads(args.version_audit.read_text(encoding="utf-8"))
    if (
        version_report.get("schema_version") != FULL_VERSION_INVENTORY_SCHEMA
        or version_report.get("prefix", "").rstrip("/") != FINAL_URI.rstrip("/")
        or version_report.get("all_version_count") != len(expected_objects)
        or version_report.get("latest_version_count") != len(expected_objects)
        or version_report.get("deletion_marker_count") != 0
    ):
        raise ValueError("Final version history is not one-version/no-delete-marker")
    versions = {row["relative"]: row for row in version_report.get("versions", [])}
    if set(versions) != set(expected_objects):
        raise ValueError("Final version object set differs")
    for relative, expected in expected_objects.items():
        observed = versions[relative]
        if (
            observed.get("is_latest") is not True
            or observed.get("version_id") != expected["version_id"]
            or observed.get("etag") != expected["etag"]
            or observed.get("bytes") != expected["bytes"]
        ):
            raise ValueError(f"Final version identity differs: {relative}")

    producing_commits = {
        receipt["producing_commit"]
        for receipt in load_receipts(args.generation_receipt + args.resume_receipt, manifest_sha)
    }
    if len(producing_commits) != 1:
        raise ValueError("Full publication producing commits differ")
    preflight_digests = {
        receipt["empty_version_audit_sha256"]
        for receipt in load_receipts(args.generation_receipt + args.resume_receipt, manifest_sha)
    }
    if len(preflight_digests) != 1:
        raise ValueError("Full publication empty-history preflight differs")
    if preflight_digests != {empty_version_audit_sha}:
        raise ValueError("publication receipts do not bind the supplied empty-history preflight")
    report = {
        "schema_version": FULL_AUDIT_SCHEMA,
        "pass": True,
        "producing_commit": producing_commits.pop(),
        "full_manifest_sha256": manifest_sha,
        "machine_audit_sha256": sha256_file(args.machine_audit),
        "empty_version_audit_sha256": empty_version_audit_sha,
        "final_prefix": FINAL_URI,
        "sample_count": expected_count,
        "core_object_count": expected_count * 4,
        "reference_object_count": expected_count * 2,
        "payload_object_count": len(expected_objects),
        "payload_bytes": sum(row["bytes"] for row in expected_objects.values()),
        "version_count": version_report["all_version_count"],
        "deletion_marker_count": version_report["deletion_marker_count"],
        "checks": [
            "complete deterministic Full manifest",
            "gap-free and non-overlapping publication ranges",
            "complete six-object sample readback on exact resume",
            "complete canonical media and Metadata machine audit",
            "stable fingerprints, SHA-256 values, ETags, checksums, and VersionIds",
            "exact canonical Final current object set",
            "exactly one version per object and no delete markers",
        ],
        "recorded_at_utc": utc_now(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
