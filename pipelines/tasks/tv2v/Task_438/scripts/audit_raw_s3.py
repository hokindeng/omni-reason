#!/usr/bin/env python3
"""Audit every Task 438 Raw payload against the frozen upstream inventory."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import RAW_PREFIX  # noqa: E402


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def parse_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("Raw prefix must use s3://")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/") + "/"


def put_create_only(
    client: object, bucket: str, key: str, body: bytes, content_type: str
) -> str:
    try:
        response = client.put_object(
            Bucket=bucket,
            Key=key,
            Body=body,
            IfNoneMatch="*",
            ChecksumSHA256=base64.b64encode(hashlib.sha256(body).digest()).decode(
                "ascii"
            ),
            ServerSideEncryption="AES256",
            ContentType=content_type,
        )
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {
            "PreconditionFailed",
            "412",
        }:
            raise
        existing = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        if existing != body:
            raise ValueError(
                f"refusing to overwrite different audit object s3://{bucket}/{key}"
            )
        return "skipped"
    if not response.get("VersionId") or not response.get("ChecksumSHA256"):
        raise ValueError(
            f"audit publication lacks VersionId or SHA-256: s3://{bucket}/{key}"
        )
    return "created"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--raw-prefix", default=RAW_PREFIX)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=64)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if (
        hashlib.sha256(args.inventory.read_bytes()).hexdigest()
        != summary["upstream_inventory_sha256"]
    ):
        raise ValueError("upstream inventory digest differs from summary")
    records = [
        json.loads(line)
        for line in args.inventory.read_text(encoding="utf-8").splitlines()
    ]
    if len(records) != int(summary["upstream_object_count"]):
        raise ValueError("upstream inventory count differs from summary")
    bucket, prefix = parse_prefix(args.raw_prefix)
    client = boto3.client("s3")

    def audit_one(record: dict[str, object]) -> dict[str, object]:
        key = prefix + str(record["relative_key"])
        head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
        if int(head["ContentLength"]) != int(record["size"]):
            raise ValueError(f"Raw size mismatch: s3://{bucket}/{key}")
        if head.get("Metadata", {}).get("source-etag") != str(record["etag"]):
            raise ValueError(f"Raw source ETag metadata mismatch: s3://{bucket}/{key}")
        if not head.get("ChecksumSHA256") or not head.get("VersionId"):
            raise ValueError(
                f"Raw object lacks checksum or VersionId: s3://{bucket}/{key}"
            )
        if head.get("ServerSideEncryption") != "AES256":
            raise ValueError(f"Raw object lacks AES256: s3://{bucket}/{key}")
        return {
            "key": key,
            "size": int(head["ContentLength"]),
            "etag": str(head["ETag"]).strip('"'),
            "version_id": head["VersionId"],
            "checksum_sha256": head["ChecksumSHA256"],
            "server_side_encryption": head["ServerSideEncryption"],
            "source_etag": str(record["etag"]),
        }

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkstemp(
            prefix="task438-raw-audit-", suffix=".jsonl", dir=args.output_jsonl.parent
        )[1]
    )
    total_bytes = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                for audited in executor.map(audit_one, records):
                    handle.write(canonical_json(audited) + "\n")
                    total_bytes += int(audited["size"])
        if total_bytes != int(summary["upstream_bytes"]):
            raise ValueError("audited Raw bytes differ from frozen upstream bytes")
        audit_digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        report = {
            "schema": "task438-raw-s3-audit/1",
            "raw_prefix": args.raw_prefix,
            "payload_object_count": len(records),
            "payload_bytes": total_bytes,
            "upstream_inventory_sha256": summary["upstream_inventory_sha256"],
            "raw_s3_inventory_sha256": audit_digest,
            "all_versioned_sha256_aes256": True,
            "valid": True,
        }
        temporary.replace(args.output_jsonl)
        report_body = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        args.output_summary.parent.mkdir(parents=True, exist_ok=True)
        args.output_summary.write_bytes(report_body)
        if args.publish:
            outcomes = [
                put_create_only(
                    client,
                    bucket,
                    prefix + "manifests/raw-s3-inventory.jsonl",
                    args.output_jsonl.read_bytes(),
                    "application/x-ndjson",
                ),
                put_create_only(
                    client,
                    bucket,
                    prefix + "manifests/raw-s3-summary.json",
                    report_body,
                    "application/json",
                ),
            ]
            report["publication"] = outcomes
        print(json.dumps(report, indent=2, sort_keys=True))
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    main()
