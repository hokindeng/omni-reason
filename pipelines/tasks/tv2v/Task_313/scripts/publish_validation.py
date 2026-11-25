#!/usr/bin/env python3
"""Create-only Task 313 Gate B publisher with exact-version readback."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import mimetypes
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src import config
from src.contracts import validate_sample_directory

CORE_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256_file(path: Path) -> tuple[bytes, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.digest(), size


def parse_prefix(uri: str, run_id: str) -> tuple[str, str]:
    if not re.fullmatch(r"[0-9a-f]{64}", run_id):
        raise ValueError("run ID must be lowercase SHA-256")
    parsed = urlparse(uri)
    task = f"{config.TASK_ID}_{config.TASK_NAME}"
    expected = f"validation/{task}/runs/{run_id}/gate-b/"
    if (
        parsed.scheme != "s3"
        or parsed.netloc != "__OMNI_TV2V_BUCKET__"
        or parsed.path.lstrip("/") != expected
    ):
        raise ValueError(
            "prefix differs from the content-addressed Task 313 Gate B prefix"
        )
    return parsed.netloc, expected


def local_inventory(
    root: Path,
    expected_commit: str,
    *,
    expected_sample_count: int = config.FORMAL_VALIDATION_COUNT,
) -> list[dict[str, Any]]:
    samples = sorted(path for path in root.iterdir() if path.is_dir())
    if len(samples) != expected_sample_count:
        raise ValueError(
            f"sample root count differs: {len(samples)} != {expected_sample_count}"
        )
    expected_ids = [
        f"{config.TASK_ID}_{config.TASK_NAME}_{index:09d}"
        for index in range(1, expected_sample_count + 1)
    ]
    if [sample.name for sample in samples] != expected_ids:
        raise ValueError(
            "sample IDs are not the complete continuous canonical sequence"
        )
    records: list[dict[str, Any]] = []
    for sample in samples:
        validate_sample_directory(sample, expected_commit=expected_commit)
        files = {
            path.relative_to(sample).as_posix()
            for path in sample.rglob("*")
            if path.is_file()
        }
        if files != CORE_FILES:
            raise ValueError(f"unexpected four-file inventory: {sample.name}")
        for relative in sorted(files):
            path = sample / relative
            digest, size = sha256_file(path)
            records.append(
                {
                    "path": path,
                    "relative": f"{sample.name}/{relative}",
                    "sha256_bytes": digest,
                    "sha256": digest.hex(),
                    "bytes": size,
                }
            )
    return records


def missing(client: Any, bucket: str, key: str) -> bool:
    try:
        client.head_object(Bucket=bucket, Key=key)
    except Exception as error:
        code = getattr(error, "response", {}).get("Error", {}).get("Code")
        if code in {"404", "NoSuchKey", "NotFound"}:
            return True
        raise
    return False


def exact_readback(
    client: Any, bucket: str, key: str, version_id: str, expected: dict[str, Any]
) -> dict[str, Any]:
    response = client.get_object(
        Bucket=bucket, Key=key, VersionId=version_id, ChecksumMode="ENABLED"
    )
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: response["Body"].read(1024 * 1024), b""):
        digest.update(block)
        size += len(block)
    response["Body"].close()
    if size != expected["bytes"] or digest.digest() != expected["sha256_bytes"]:
        raise ValueError(f"exact S3 readback differs: {expected['relative']}")
    if response.get("ServerSideEncryption") != "AES256":
        raise ValueError(f"SSE-S3 missing: {expected['relative']}")
    encoded = base64.b64encode(expected["sha256_bytes"]).decode("ascii")
    if response.get("ChecksumSHA256") not in {None, encoded}:
        raise ValueError(f"native S3 checksum differs: {expected['relative']}")
    if response.get("Metadata", {}).get("sha256") not in {None, expected["sha256"]}:
        raise ValueError(f"S3 sha256 metadata differs: {expected['relative']}")
    return {
        "relative": expected["relative"],
        "key": key,
        "bytes": size,
        "sha256": expected["sha256"],
        "version_id": version_id,
        "etag": response["ETag"].strip('"'),
        "sse": "AES256",
    }


def publish(
    client: Any, records: list[dict[str, Any]], bucket: str, prefix: str, *, apply: bool
) -> tuple[list[dict[str, Any]], int, int]:
    verified: list[dict[str, Any]] = []
    created = resumed = 0
    for record in records:
        key = prefix + record["relative"]
        if missing(client, bucket, key):
            if not apply:
                raise ValueError(
                    f"missing object in verify-only mode: s3://{bucket}/{key}"
                )
            with record["path"].open("rb") as body:
                result = client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=body,
                    ContentLength=record["bytes"],
                    ContentType=mimetypes.guess_type(record["path"].name)[0]
                    or "application/octet-stream",
                    Metadata={"sha256": record["sha256"]},
                    ChecksumSHA256=base64.b64encode(record["sha256_bytes"]).decode(
                        "ascii"
                    ),
                    ServerSideEncryption="AES256",
                    IfNoneMatch="*",
                )
            version_id = result.get("VersionId")
            if not version_id:
                raise ValueError(
                    f"S3 create returned no VersionId: {record['relative']}"
                )
            created += 1
        else:
            head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
            version_id = head.get("VersionId")
            if not version_id:
                raise ValueError(
                    f"existing S3 object has no VersionId: {record['relative']}"
                )
            resumed += 1
        verified.append(exact_readback(client, bucket, key, version_id, record))
    listed = []
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=prefix
    ):
        listed.extend(item["Key"] for item in page.get("Contents", []))
    if sorted(listed) != sorted(prefix + record["relative"] for record in records):
        raise ValueError("remote prefix contains missing or unexpected objects")
    return verified, created, resumed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(args.receipt)
    if not re.fullmatch(r"[0-9a-f]{40}", args.producing_commit):
        raise ValueError("producing commit must be full lowercase Git SHA")
    bucket, prefix = parse_prefix(args.prefix, args.run_id)
    records = local_inventory(
        args.source_root,
        args.producing_commit,
        expected_sample_count=config.FORMAL_VALIDATION_COUNT,
    )
    import boto3

    client = boto3.client("s3", region_name=args.region)
    verified, created, resumed = publish(
        client, records, bucket, prefix, apply=args.apply
    )
    receipt = {
        "schema_version": "tv2v-task313-s3-readback/1",
        "run_id": args.run_id,
        "s3_prefix": args.prefix,
        "producing_commit": args.producing_commit,
        "verification": "complete-exact-versionid-readback",
        "mode": "create-only-apply" if args.apply else "verify-only-resume",
        "sample_count": config.FORMAL_VALIDATION_COUNT,
        "core_object_count": config.FORMAL_VALIDATION_COUNT * 4,
        "payload_object_count": len(records),
        "payload_bytes": sum(record["bytes"] for record in records),
        "created_count": created,
        "resumed_count": resumed,
        "objects": verified,
        "verified_at_utc": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "pass": True,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "created": created,
                "resumed": resumed,
                "objects": len(records),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
