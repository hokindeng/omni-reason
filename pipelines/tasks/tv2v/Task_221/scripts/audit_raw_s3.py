#!/usr/bin/env python3
"""Freeze the latest immutable S3 identity for the complete Task 221 Raw prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import boto3

EXPECTED_PAYLOAD_FILES = 4_918
EXPECTED_PAYLOAD_BYTES = 442_819_174_487
TFDS_SUFFIX = "/tfds/"


def canonical_line(value: dict[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8") + b"\n"


def current_objects(client: Any, bucket: str, prefix: str) -> list[dict[str, Any]]:
    paginator = client.get_paginator("list_objects_v2")
    records: list[dict[str, Any]] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        records.extend(page.get("Contents", []))
    records.sort(key=lambda item: item["Key"].encode("utf-8"))
    return records


def audit_record(client: Any, bucket: str, item: dict[str, Any]) -> dict[str, Any]:
    head = client.head_object(
        Bucket=bucket,
        Key=item["Key"],
        ChecksumMode="ENABLED",
    )
    checksum = head.get("ChecksumSHA256")
    if not checksum:
        raise ValueError(f"missing S3 SHA-256 checksum: {item['Key']}")
    if int(head["ContentLength"]) != int(item["Size"]):
        raise ValueError(f"list/head byte mismatch: {item['Key']}")
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError(f"missing current VersionId: {item['Key']}")
    return {
        "key": item["Key"],
        "bytes": int(item["Size"]),
        "etag": str(item["ETag"]).strip('"'),
        "version_id": version_id,
        "checksum_sha256_base64": checksum,
        "checksum_type": head.get("ChecksumType"),
        "server_side_encryption": head.get("ServerSideEncryption"),
        "last_modified_utc": item["LastModified"].isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument(
        "--prefix",
        default=(
            "raw/taxonomy/"
            "Task_221_rigid_body_3d_velocity_visualization_data-pipeline/"
        ),
    )
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 64:
        parser.error("--workers must be between 1 and 64")
    if not args.prefix.endswith("/"):
        parser.error("--prefix must end with /")
    client = boto3.client("s3", region_name=args.region)
    versions = current_objects(client, args.bucket, args.prefix)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(
            executor.map(
                lambda item: audit_record(client, args.bucket, item), versions
            )
        )
    records.sort(key=lambda item: item["key"].encode("utf-8"))
    payload_prefix = args.prefix.rstrip("/") + TFDS_SUFFIX
    payload = [item for item in records if item["key"].startswith(payload_prefix)]
    payload_bytes = sum(item["bytes"] for item in payload)
    if len(payload) != EXPECTED_PAYLOAD_FILES or payload_bytes != EXPECTED_PAYLOAD_BYTES:
        raise ValueError(
            f"S3 payload mismatch: files={len(payload)} bytes={payload_bytes}"
        )
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with args.output_jsonl.open("wb") as handle:
        for record in records:
            line = canonical_line(record)
            handle.write(line)
            digest.update(line)
    summary = {
        "schema_version": "task221-raw-s3-inventory/1",
        "bucket": args.bucket,
        "prefix": args.prefix,
        "region": args.region,
        "latest_object_count": len(records),
        "latest_object_bytes": sum(item["bytes"] for item in records),
        "payload_object_count": len(payload),
        "payload_bytes": payload_bytes,
        "all_objects_have_version_id": all(bool(item["version_id"]) for item in records),
        "all_objects_have_sha256_checksum": all(
            bool(item["checksum_sha256_base64"]) for item in records
        ),
        "inventory_jsonl_sha256": digest.hexdigest(),
    }
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
