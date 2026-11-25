#!/usr/bin/env python3
"""Independently re-read every fixed S3 VersionId and SHA-256 its full body."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(TASK_ROOT), str(REPOSITORY_ROOT)]

from src.pipeline.identity import canonical_digest, write_json_create_only  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--publication", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    publication = json.loads(args.publication.read_text(encoding="utf-8"))
    client = boto3.client("s3", config=Config(retries={"mode": "standard", "max_attempts": 10}))
    results = []
    for row in publication["objects"]:
        parsed = urlparse(row["s3_uri"])
        bucket, key = parsed.netloc, parsed.path.lstrip("/")
        current = client.head_object(Bucket=bucket, Key=key)
        if current.get("VersionId") != row["version_id"]:
            raise RuntimeError(f"current S3 VersionId changed: {row['s3_uri']}")
        response = client.get_object(
            Bucket=bucket,
            Key=key,
            VersionId=row["version_id"],
            ChecksumMode="ENABLED",
        )
        digest = hashlib.sha256()
        byte_count = 0
        try:
            for chunk in iter(lambda: response["Body"].read(8 << 20), b""):
                digest.update(chunk)
                byte_count += len(chunk)
        finally:
            response["Body"].close()
        if digest.hexdigest() != row["sha256"] or byte_count != row["bytes"]:
            raise RuntimeError(f"S3 exact-VersionId readback differs: {row['s3_uri']}")
        results.append(
            {
                "s3_uri": row["s3_uri"],
                "version_id": row["version_id"],
                "bytes": byte_count,
                "sha256": digest.hexdigest(),
                "current_version_unchanged": True,
                "full_get": True,
            }
        )
    report = {
        "schema": "eventkitchen-gate-b-s3-independent-readback/1",
        "publication_receipt_digest": publication["receipt_digest"],
        "object_count": len(results),
        "objects": results,
        "all_current_version_ids_unchanged": True,
        "all_full_get_sha256_match": True,
        "status": "PASS",
    }
    report["receipt_digest"] = canonical_digest(report)
    write_json_create_only(args.output, report)
    print(report["receipt_digest"])


if __name__ == "__main__":
    main()
