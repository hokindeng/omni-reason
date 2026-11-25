#!/usr/bin/env python3
"""Full exact-VersionId readback audit for the five Task 329 Raw archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import ARCHIVES, RAW_ARCHIVE_BYTES, SOURCE_REVISION, TASK_ID
from scripts.intake_raw import BUCKET, PREFIX, current_keys


def stream_sha256(client: Any, key: str, version_id: str) -> tuple[int, str]:
    response = client.get_object(Bucket=BUCKET, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    size = 0
    body = response["Body"]
    try:
        while True:
            block = body.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            size += len(block)
    finally:
        body.close()
    return size, digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intake-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--region", default="us-east-2")
    args = parser.parse_args()
    intake = json.loads(args.intake_receipt.read_text(encoding="utf-8"))
    if (
        intake.get("task") != TASK_ID
        or intake.get("source_revision") != SOURCE_REVISION
        or intake.get("object_count") != len(ARCHIVES)
        or intake.get("object_bytes") != RAW_ARCHIVE_BYTES
    ):
        raise ValueError("Raw intake receipt identity differs")
    specifications = {spec.filename: spec for spec in ARCHIVES}
    client = boto3.client("s3", region_name=args.region)
    listed = current_keys(client)
    expected_keys = {PREFIX + spec.filename for spec in ARCHIVES}
    if {item["Key"] for item in listed} != expected_keys:
        raise ValueError("live Raw key set differs from five pinned archives")
    records = []
    for item in intake["records"]:
        spec = specifications[item["filename"]]
        size, digest = stream_sha256(client, item["key"], item["version_id"])
        if size != spec.size or digest != spec.sha256:
            raise ValueError(f"version readback differs: {spec.filename}")
        head = client.head_object(
            Bucket=BUCKET, Key=item["key"], VersionId=item["version_id"],
            ChecksumMode="ENABLED",
        )
        records.append(
            {
                **item,
                "readback_bytes": size,
                "readback_sha256": digest,
                "head_checksum_sha256_base64": head.get("ChecksumSHA256"),
                "head_checksum_type": head.get("ChecksumType"),
                "readback_status": "PASS",
            }
        )
    records.sort(key=lambda item: item["key"].encode("utf-8"))
    report = {
        "schema_version": "task329-raw-readback/1",
        "task": TASK_ID,
        "source_revision": SOURCE_REVISION,
        "bucket": BUCKET,
        "prefix": PREFIX,
        "object_count": len(records),
        "object_bytes": sum(item["readback_bytes"] for item in records),
        "all_exact_version_readback_pass": all(
            item["readback_status"] == "PASS" for item in records
        ),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in (
        "object_count", "object_bytes", "all_exact_version_readback_pass"
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
