#!/usr/bin/env python3
"""Merge shard receipts and verify the complete create-only Task 328 Full run in S3."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

import boto3
from botocore.exceptions import ClientError


SHA256 = re.compile(r"[0-9a-f]{64}")
TASK_SLUG = "Task_328_bimanual_manipulation_process_panel"
EXPECTED_RELATIVE = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference/auxiliary.mp4",
}


def canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def normalize_run_prefix(value: str) -> str:
    if value.startswith("/") or ".." in PurePosixPath(value).parts:
        raise ValueError("unsafe run prefix")
    value = value.rstrip("/") + "/"
    expected = f"final/taxonomy/{TASK_SLUG}/runs/"
    if not value.startswith(expected):
        raise ValueError("Full run prefix is outside the Task 328 Final namespace")
    return value


def evidence_receipts(client: Any, *, bucket: str, run_prefix: str) -> list[tuple[str, bytes]]:
    prefix = run_prefix + "_evidence/shards/"
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(item["Key"] for item in page.get("Contents", []))
    if len(keys) != 8 or not all(key.endswith(".json") for key in keys):
        raise ValueError(f"Full shard evidence roster differs: {keys}")
    result: list[tuple[str, bytes]] = []
    for key in sorted(keys):
        response = client.get_object(Bucket=bucket, Key=key)
        payload = response["Body"].read()
        digest = hashlib.sha256(payload).hexdigest()
        if response.get("Metadata", {}).get("sha256") != digest:
            raise ValueError(f"Full shard evidence digest differs: {key}")
        result.append((key, payload))
    return result


def list_samples(client: Any, *, bucket: str, prefix: str) -> dict[str, int]:
    observed: dict[str, int] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            key = item["Key"]
            if key in observed:
                raise ValueError(f"duplicate listed key: {key}")
            observed[key] = item["Size"]
    return observed


def put_evidence(
    client: Any, *, bucket: str, key: str, payload: bytes, digest: str
) -> str:
    try:
        result = client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
            raise
    else:
        if result["ContentLength"] != len(payload) or result.get("Metadata", {}).get("sha256") != digest:
            raise ValueError("existing Full audit object conflicts")
        return "revalidated"
    client.put_object(
        Bucket=bucket,
        Key=key,
        Body=payload,
        ContentLength=len(payload),
        ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode("ascii"),
        ContentType="application/json",
        Metadata={"sha256": digest},
        IfNoneMatch="*",
    )
    return "created"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--run-prefix", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-selection-sha256", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        raise ValueError("expected commit differs")
    if not SHA256.fullmatch(args.expected_selection_sha256):
        raise ValueError("expected selection digest differs")
    run_prefix = normalize_run_prefix(args.run_prefix)
    sample_prefix = run_prefix + "samples/"
    client = boto3.client("s3", region_name="us-east-2")
    receipts = evidence_receipts(client, bucket=args.bucket, run_prefix=run_prefix)
    ranges = []
    expected_objects: dict[str, int] = {}
    receipt_records = []
    payload_bytes = 0
    for key, encoded in receipts:
        receipt = json.loads(encoded)
        if (
            receipt.get("schema") != "task328-full-shard-upload/1"
            or receipt.get("pass") is not True
            or receipt.get("bucket") != args.bucket
            or receipt.get("prefix") != sample_prefix
            or receipt.get("pipeline_commit") != args.expected_commit
            or receipt.get("selection_sha256") != args.expected_selection_sha256
        ):
            raise ValueError(f"Full shard receipt contract differs: {key}")
        ranges.append(receipt["sample_range"])
        if receipt["sample_count"] != receipt["sample_range"][1] - receipt["sample_range"][0]:
            raise ValueError(f"Full shard sample count differs: {key}")
        if receipt["object_count"] != receipt["sample_count"] * 5:
            raise ValueError(f"Full shard object count differs: {key}")
        for item in receipt["objects"]:
            if item["relative"] not in EXPECTED_RELATIVE or not SHA256.fullmatch(item["sha256"]):
                raise ValueError(f"Full shard object identity differs: {key}")
            if item["key"] in expected_objects:
                raise ValueError(f"Full shard receipts overlap: {item['key']}")
            expected_objects[item["key"]] = item["bytes"]
        payload_bytes += receipt["payload_bytes"]
        receipt_records.append(
            {
                "key": key,
                "sha256": hashlib.sha256(encoded).hexdigest(),
                "sample_range": receipt["sample_range"],
                "sample_count": receipt["sample_count"],
                "object_count": receipt["object_count"],
                "payload_bytes": receipt["payload_bytes"],
            }
        )
    expected_ranges = [[index * 8_840, (index + 1) * 8_840] for index in range(8)]
    if sorted(ranges) != expected_ranges:
        raise ValueError(f"Full shard ranges differ: {sorted(ranges)}")
    if len(expected_objects) != 353_600:
        raise ValueError("Full object receipt count differs")
    observed_objects = list_samples(client, bucket=args.bucket, prefix=sample_prefix)
    if observed_objects != expected_objects:
        missing = sorted(set(expected_objects) - set(observed_objects))[:10]
        extra = sorted(set(observed_objects) - set(expected_objects))[:10]
        size_mismatch = sorted(
            key
            for key in set(observed_objects) & set(expected_objects)
            if observed_objects[key] != expected_objects[key]
        )[:10]
        raise ValueError(
            f"Full S3 readback differs: missing={missing}, extra={extra}, size_mismatch={size_mismatch}"
        )
    report = {
        "schema": "task328-full-run-audit/1",
        "bucket": args.bucket,
        "run_prefix": run_prefix,
        "sample_prefix": sample_prefix,
        "pipeline_commit": args.expected_commit,
        "selection_sha256": args.expected_selection_sha256,
        "sample_count": 70_720,
        "sample_object_count": len(observed_objects),
        "payload_bytes": payload_bytes,
        "shards": sorted(receipt_records, key=lambda item: item["sample_range"]),
        "checks": {
            "eight_immutable_shards": "PASS",
            "source_order_complete_population": "PASS",
            "five_part_sample_layout": "PASS",
            "create_only_receipts": "PASS",
            "s3_key_and_size_readback": "PASS",
        },
        "pass": True,
    }
    encoded = canonical_json(report)
    digest = hashlib.sha256(encoded).hexdigest()
    output = Path(args.output)
    if output.exists() and output.read_bytes() != encoded:
        raise ValueError("existing Full run audit differs")
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(encoded)
    evidence_key = run_prefix + "_evidence/full-run-audit.json"
    status = put_evidence(
        client,
        bucket=args.bucket,
        key=evidence_key,
        payload=encoded,
        digest=digest,
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "samples": 70_720,
                "objects": len(observed_objects),
                "payload_bytes": payload_bytes,
                "audit_sha256": digest,
                "evidence_status": status,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
