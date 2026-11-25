#!/usr/bin/env python3
"""Create-only staging and immutable S3 receipt for Task 614 Raw B3D files."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import urlencode, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import sha256_file  # noqa: E402
from src.pipeline.config import RAW_PREFIX, TASK_ID  # noqa: E402
from src.pipeline.pipeline import PipelineError, load_manifest  # noqa: E402

OWNER_TAG = "task-owner"


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def parse_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise PipelineError(f"invalid S3 prefix: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def source_rows(manifest: dict) -> list[dict]:
    unique: dict[str, dict] = {}
    for row in manifest["candidates"]:
        key = row["source_relpath"]
        identity = {
            "source_relpath": key,
            "size_bytes": row["source_size_bytes"],
            "sha256": row["source_sha256"],
        }
        if key in unique and unique[key] != identity:
            raise PipelineError(f"conflicting source identities: {key}")
        unique[key] = identity
    return [unique[key] for key in sorted(unique)]


def is_collision(error: Exception) -> bool:
    response = getattr(error, "response", {})
    return response.get("Error", {}).get("Code") in {
        "PreconditionFailed", "ConditionalRequestConflict"
    } or response.get("ResponseMetadata", {}).get("HTTPStatusCode") in {409, 412}


def verify(client, bucket: str, key: str, row: dict, version_id: str | None) -> dict:
    request = {"Bucket": bucket, "Key": key, "ChecksumMode": "ENABLED"}
    if version_id:
        request["VersionId"] = version_id
    head = client.head_object(**request)
    observed_version = head.get("VersionId")
    checksum = base64.b64encode(bytes.fromhex(row["sha256"])).decode("ascii")
    if (
        not observed_version
        or int(head.get("ContentLength", -1)) != row["size_bytes"]
        or head.get("ChecksumSHA256") != checksum
        or head.get("Metadata", {}).get("sha256") != row["sha256"]
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise PipelineError(f"Raw readback identity mismatch: {key}")
    tags = client.get_object_tagging(Bucket=bucket, Key=key, VersionId=observed_version)
    tag_map = {item["Key"]: item["Value"] for item in tags.get("TagSet", [])}
    if tag_map.get("Owner") != OWNER_TAG or tag_map.get("Task") != TASK_ID:
        raise PipelineError(f"Raw object tags mismatch: {key}")
    return {
        **row,
        "version_id": observed_version,
        "etag": str(head.get("ETag", "")).strip('"'),
        "server_side_encryption": "AES256",
        "owner_tag": OWNER_TAG,
    }


def stage_one(client, bucket: str, prefix: str, raw_root: Path, row: dict) -> dict:
    path = (raw_root / row["source_relpath"]).resolve()
    if raw_root not in path.parents or not path.is_file() or path.is_symlink():
        raise PipelineError(f"unsafe or missing local Raw file: {row['source_relpath']}")
    if path.stat().st_size != row["size_bytes"] or sha256_file(path) != row["sha256"]:
        raise PipelineError(f"local Raw identity changed: {row['source_relpath']}")
    key = f"{prefix}/{row['source_relpath']}"
    try:
        head = client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
        version_id = head.get("VersionId")
        status = "verified-existing"
    except Exception as error:
        response = getattr(error, "response", {})
        if response.get("ResponseMetadata", {}).get("HTTPStatusCode") != 404 and response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
            raise
        try:
            with path.open("rb") as stream:
                put = client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=stream,
                    ContentLength=row["size_bytes"],
                    IfNoneMatch="*",
                    ServerSideEncryption="AES256",
                    ChecksumSHA256=base64.b64encode(bytes.fromhex(row["sha256"])).decode("ascii"),
                    Metadata={"sha256": row["sha256"]},
                    Tagging=urlencode({"Owner": OWNER_TAG, "Task": TASK_ID, "Stage": "Raw"}),
                )
            version_id = put.get("VersionId")
            status = "created"
        except Exception as error:
            if not is_collision(error):
                raise
            version_id = None
            status = "verified-existing"
    verified = verify(client, bucket, key, row, version_id)
    verified["status"] = status
    return verified


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    if not 1 <= args.workers <= 8:
        raise SystemExit("workers must be between 1 and 8")
    manifest = load_manifest(args.manifest)
    rows = source_rows(manifest)
    plan = {
        "schema": "task-614-raw-s3-receipt/1" if args.apply else "task-614-raw-stage-plan/1",
        "apply": args.apply,
        "raw_s3_prefix": RAW_PREFIX,
        "manifest_sha256": sha256_file(args.manifest),
        "object_count": len(rows),
        "total_bytes": sum(row["size_bytes"] for row in rows),
        "objects": rows,
    }
    if args.apply:
        import boto3
        from botocore.config import Config

        bucket, prefix = parse_prefix(RAW_PREFIX)
        client = boto3.client(
            "s3",
            region_name="us-east-2",
            config=Config(max_pool_connections=12, retries={"max_attempts": 10, "mode": "adaptive"}),
        )
        raw_root = args.raw_root.resolve()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            staged = list(executor.map(lambda row: stage_one(client, bucket, prefix, raw_root, row), rows))
        staged.sort(key=lambda row: row["source_relpath"])
        plan["objects"] = staged
        plan["created_count"] = sum(row["status"] == "created" for row in staged)
        plan["verified_existing_count"] = sum(row["status"] == "verified-existing" for row in staged)
        plan["receipt_digest"] = canonical_sha256([{key: value for key, value in row.items() if key != "status"} for row in staged])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in plan.items() if key != "objects"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
