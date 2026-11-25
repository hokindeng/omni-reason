#!/usr/bin/env python3
"""Version-bind and fully read back every Task 221 Validation payload object."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import boto3

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def current_objects(client: Any, bucket: str, prefix: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            result[item["Key"]] = item
    return result


def audit_one(
    client: Any,
    bucket: str,
    key: str,
    version: dict[str, Any],
    local_path: Path,
) -> dict[str, Any]:
    local_bytes = local_path.stat().st_size
    local_sha = sha256_file(local_path)
    head = client.head_object(
        Bucket=bucket,
        Key=key,
        ChecksumMode="ENABLED",
    )
    if int(head["ContentLength"]) != local_bytes:
        raise ValueError(f"S3 byte mismatch: {key}")
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError(f"S3 VersionId is missing: {key}")
    if not head.get("ChecksumSHA256"):
        raise ValueError(f"S3 checksum is missing: {key}")
    response = client.get_object(
        Bucket=bucket, Key=key, VersionId=version_id
    )
    readback_digest = hashlib.sha256()
    readback_bytes = 0
    for block in iter(lambda: response["Body"].read(8 * 1024 * 1024), b""):
        readback_digest.update(block)
        readback_bytes += len(block)
    response["Body"].close()
    if readback_bytes != local_bytes or readback_digest.hexdigest() != local_sha:
        raise ValueError(f"full S3 readback mismatch: {key}")
    return {
        "key": key,
        "bytes": local_bytes,
        "sha256": local_sha,
        "version_id": version_id,
        "etag": str(version["ETag"]).strip('"'),
        "checksum_sha256_base64": head["ChecksumSHA256"],
        "checksum_type": head.get("ChecksumType"),
        "server_side_encryption": head.get("ServerSideEncryption"),
        "last_modified_utc": version["LastModified"].isoformat(),
        "full_readback": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.prefix.endswith("/"):
        parser.error("--prefix must end with /")
    sample_dirs = sorted(
        path
        for path in args.samples_dir.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    )
    if not sample_dirs:
        raise ValueError("Validation sample set is empty")
    expected: dict[str, Path] = {}
    for directory in sample_dirs:
        names = {path.name for path in directory.iterdir() if path.is_file()}
        if names != FILES:
            raise ValueError(f"four-file contract mismatch: {directory.name}")
        for name in sorted(FILES):
            expected[f"{args.prefix}{directory.name}/{name}"] = directory / name
    client = boto3.client("s3", region_name=args.region)
    versions = current_objects(client, args.bucket, args.prefix)
    if set(versions) != set(expected):
        raise ValueError(
            "S3 Validation payload key set differs: "
            f"missing={sorted(set(expected) - set(versions))[:3]} "
            f"extra={sorted(set(versions) - set(expected))[:3]}"
        )
    ordered_keys = sorted(expected, key=lambda value: value.encode("utf-8"))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(
            executor.map(
                lambda key: audit_one(
                    client, args.bucket, key, versions[key], expected[key]
                ),
                ordered_keys,
            )
        )
    report = {
        "schema_version": "task221-validation-s3-inventory/1",
        "bucket": args.bucket,
        "prefix": args.prefix,
        "region": args.region,
        "sample_count": len(sample_dirs),
        "payload_object_count": len(records),
        "payload_bytes": sum(item["bytes"] for item in records),
        "all_latest_versions": True,
        "all_versioned": all(bool(item["version_id"]) for item in records),
        "all_s3_sha256_checksums_present": all(
            bool(item["checksum_sha256_base64"]) for item in records
        ),
        "all_full_readbacks_match_local_sha256": True,
        "objects": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in (
        "sample_count", "payload_object_count", "payload_bytes", "all_versioned",
        "all_s3_sha256_checksums_present", "all_full_readbacks_match_local_sha256",
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
