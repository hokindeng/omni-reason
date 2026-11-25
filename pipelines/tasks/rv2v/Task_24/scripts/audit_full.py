#!/usr/bin/env python3
"""Audit complete Task 24 Final inventory after a create-only run and full readback."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from scripts.generate import OUTPUT_FILES  # noqa: E402
from src.config import (  # noqa: E402
    EXPECTED_FULL_UNITS,
    FINAL_AUDIT_SCHEMA,
    FINAL_URI,
    GENERATION_RECEIPT_SCHEMA,
    SOURCE_INVENTORY_SHA256,
)
from src.source import load_full_manifest, parse_s3_uri, sha256_file  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-manifest", type=Path, required=True)
    parser.add_argument("--generation-receipt", type=Path, required=True)
    parser.add_argument("--resume-receipt", type=Path, required=True)
    parser.add_argument("--version-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def _load_receipt(path: Path) -> dict[str, Any]:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("schema_version") != GENERATION_RECEIPT_SCHEMA:
        raise ValueError(f"generation receipt schema differs: {path}")
    destination = receipt.get("destination_prefix")
    if (
        receipt.get("stage") != "full-final"
        or not isinstance(destination, str)
        or destination.rstrip("/") != FINAL_URI.rstrip("/")
    ):
        raise ValueError(f"generation receipt is not canonical Full: {path}")
    return receipt


def _sample_map(receipt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    samples = receipt.get("samples")
    if not isinstance(samples, list) or len(samples) != EXPECTED_FULL_UNITS:
        raise ValueError("generation receipt sample count differs")
    result = {item["sample_id"]: item for item in samples}
    if len(result) != EXPECTED_FULL_UNITS:
        raise ValueError("generation receipt sample IDs are not unique")
    return result


def main() -> int:
    args = parse_args()
    manifest = load_full_manifest(args.full_manifest)
    first = _load_receipt(args.generation_receipt)
    resume = _load_receipt(args.resume_receipt)
    expected_manifest_sha = sha256_file(args.full_manifest)
    for receipt in (first, resume):
        if (
            receipt.get("source_inventory_sha256") != SOURCE_INVENTORY_SHA256
            or receipt.get("selection_manifest_sha256") != expected_manifest_sha
            or receipt.get("sample_count") != EXPECTED_FULL_UNITS
            or receipt.get("core_object_count") != EXPECTED_FULL_UNITS * 4
            or receipt.get("reference_object_count") != EXPECTED_FULL_UNITS
            or receipt.get("payload_object_count") != EXPECTED_FULL_UNITS * 5
        ):
            raise ValueError("generation receipt aggregate identity differs")
    if first.get("producing_commit") != resume.get("producing_commit"):
        raise ValueError("generation/resume producing commits differ")
    if resume.get("resumed_sample_count") != EXPECTED_FULL_UNITS:
        raise ValueError("second generation invocation did not resume every Full sample")

    expected_ids = {item["sample_id"] for item in manifest["samples"]}
    first_samples = _sample_map(first)
    resume_samples = _sample_map(resume)
    if set(first_samples) != expected_ids or set(resume_samples) != expected_ids:
        raise ValueError("generation receipt sample set differs from Full manifest")
    expected_objects: dict[str, dict[str, Any]] = {}
    for sample_id in sorted(expected_ids):
        left = first_samples[sample_id]
        right = resume_samples[sample_id]
        if left["sample_fingerprint"] != right["sample_fingerprint"]:
            raise ValueError(f"sample fingerprint differs on resume: {sample_id}")
        left_objects = {item["relative"]: item for item in left["objects"]}
        right_objects = {item["relative"]: item for item in right["objects"]}
        expected_relatives = {f"{sample_id}/{relative}" for relative in OUTPUT_FILES}
        if set(left_objects) != expected_relatives or set(right_objects) != expected_relatives:
            raise ValueError(f"sample object inventory differs: {sample_id}")
        for relative in expected_relatives:
            identity_fields = ("bytes", "sha256", "etag", "checksum_sha256", "version_id")
            if any(left_objects[relative][field] != right_objects[relative][field] for field in identity_fields):
                raise ValueError(f"sample object changed on resume: {relative}")
            expected_objects[relative] = left_objects[relative]

    import boto3

    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    client = session.client("s3")
    bucket, prefix = parse_s3_uri(FINAL_URI)
    listed: dict[str, int] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        for item in page.get("Contents", []):
            relative = item["Key"][len(prefix) + 1 :]
            listed[relative] = item["Size"]
    if set(listed) != set(expected_objects):
        missing = sorted(set(expected_objects) - set(listed))[:5]
        extra = sorted(set(listed) - set(expected_objects))[:5]
        raise ValueError(f"Final object set differs; missing={missing}, extra={extra}")
    if any(listed[key] != expected_objects[key]["bytes"] for key in listed):
        raise ValueError("Final listed byte count differs from generation receipt")

    versions = json.loads(args.version_audit.read_text(encoding="utf-8"))
    if (
        versions.get("prefix", "").rstrip("/") != FINAL_URI.rstrip("/")
        or versions.get("all_version_count") != EXPECTED_FULL_UNITS * 5
        or versions.get("latest_version_count") != EXPECTED_FULL_UNITS * 5
        or versions.get("deletion_marker_count") != 0
    ):
        raise ValueError("Final version audit is not a one-version, no-delete-marker inventory")
    version_map = {item["relative"]: item for item in versions.get("versions", [])}
    if set(version_map) != set(expected_objects):
        raise ValueError("Final version audit object set differs")
    for relative, expected in expected_objects.items():
        observed = version_map[relative]
        if (
            observed.get("is_latest") is not True
            or observed.get("version_id") != expected["version_id"]
            or observed.get("etag") != expected["etag"]
            or observed.get("bytes") != expected["bytes"]
        ):
            raise ValueError(f"Final version identity differs: {relative}")

    report = {
        "schema_version": FINAL_AUDIT_SCHEMA,
        "pass": True,
        "task": first["task"],
        "producing_commit": first["producing_commit"],
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "full_manifest_sha256": expected_manifest_sha,
        "final_prefix": FINAL_URI,
        "sample_count": EXPECTED_FULL_UNITS,
        "payload_object_count": len(expected_objects),
        "core_object_count": EXPECTED_FULL_UNITS * 4,
        "reference_object_count": EXPECTED_FULL_UNITS,
        "payload_bytes": sum(item["bytes"] for item in expected_objects.values()),
        "initial_resumed_sample_count": first["resumed_sample_count"],
        "resume_verified_sample_count": resume["resumed_sample_count"],
        "version_count": versions["all_version_count"],
        "deletion_marker_count": versions["deletion_marker_count"],
        "checks": [
            "complete deterministic Full manifest",
            "exact canonical Final object set",
            "all five objects reconstructed and byte-read on resume",
            "stable sample fingerprints and object identities",
            "exactly one current version per object",
            "no deletion markers",
        ],
        "recorded_at_utc": utc_now(),
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
