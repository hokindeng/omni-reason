#!/usr/bin/env python3
"""Create-only staging and immutable S3 HEAD receipt for Task 367 Raw."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import sys
from pathlib import Path
from urllib.parse import urlencode, urlparse

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import PipelineError, canonical_sha256, write_json  # noqa: E402


def _load_inventory(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "task-367-source-inventory/1":
        raise PipelineError("source inventory schema differs")
    if payload.get("state") != "local-prestage":
        raise PipelineError("Raw staging requires a local-prestage source inventory")
    if payload.get("raw_s3_prefix") != DEFAULT_CONFIG.raw_s3_prefix:
        raise PipelineError("source inventory Raw prefix differs")
    if payload.get("video_count") != 236 or payload.get("object_count") != 711:
        raise PipelineError("source inventory census differs")
    unsigned = {key: value for key, value in payload.items() if key != "source_inventory_sha256"}
    if payload.get("source_inventory_sha256") != canonical_sha256(unsigned):
        raise PipelineError("source inventory digest differs")
    objects = payload.get("objects")
    if not isinstance(objects, list) or len(objects) != 711:
        raise PipelineError("source inventory object rows differ")
    return payload


def _parse_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise PipelineError(f"invalid S3 prefix: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def _is_missing(error: ClientError) -> bool:
    code = error.response.get("Error", {}).get("Code")
    status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return code in {"404", "NoSuchKey", "NotFound"} or status == 404


def _head(client, bucket: str, key: str, version_id: str | None = None) -> dict | None:
    request = {"Bucket": bucket, "Key": key, "ChecksumMode": "ENABLED"}
    if version_id:
        request["VersionId"] = version_id
    try:
        return client.head_object(**request)
    except ClientError as error:
        if _is_missing(error):
            return None
        raise


def _verify_remote(
    client,
    *,
    bucket: str,
    prefix: str,
    key: str,
    expected_size: int,
    expected_sha256: str,
    version_id: str | None,
) -> dict:
    head = _head(client, bucket, key, version_id)
    if head is None:
        raise PipelineError(f"staged Raw object is missing: s3://{bucket}/{key}")
    observed_version = head.get("VersionId")
    if not observed_version:
        raise PipelineError(f"S3 VersionId is missing: {key}")
    expected_checksum = base64.b64encode(bytes.fromhex(expected_sha256)).decode("ascii")
    if (
        int(head.get("ContentLength", -1)) != expected_size
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != expected_sha256
        or head.get("ChecksumSHA256") != expected_checksum
    ):
        raise PipelineError(f"staged Raw identity differs: s3://{bucket}/{key}")
    tags = client.get_object_tagging(Bucket=bucket, Key=key, VersionId=observed_version)
    tag_map = {item["Key"]: item["Value"] for item in tags.get("TagSet", [])}
    if tag_map.get("Owner") != "task-owner" or tag_map.get("Task") != "Task_367":
        raise PipelineError(f"staged Raw tags differ: s3://{bucket}/{key}")
    etag = str(head.get("ETag", "")).strip('"')
    if not etag:
        raise PipelineError(f"S3 ETag is missing: {key}")
    return {
        "key": key.removeprefix(prefix + "/"),
        "size_bytes": expected_size,
        "sha256": expected_sha256,
        "version_id": observed_version,
        "etag": etag,
        "server_side_encryption": "AES256",
        "owner_tag": "task-owner",
    }


def _stage_one(client, *, bucket: str, prefix: str, raw_root: Path, row: dict) -> dict:
    relative_key = row.get("key")
    size = row.get("size_bytes")
    digest = row.get("sha256")
    if not isinstance(relative_key, str) or not isinstance(size, int) or not isinstance(digest, str):
        raise PipelineError("source inventory row is malformed")
    local_path = raw_root / relative_key
    if not local_path.is_file() or local_path.is_symlink() or local_path.stat().st_size != size:
        raise PipelineError(f"local Raw object changed: {relative_key}")
    key = f"{prefix}/{relative_key}"
    existing = _head(client, bucket, key)
    status = "verified-existing"
    if existing is None:
        with local_path.open("rb") as stream:
            try:
                response = client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=stream,
                    ContentLength=size,
                    IfNoneMatch="*",
                    ServerSideEncryption="AES256",
                    ChecksumSHA256=base64.b64encode(bytes.fromhex(digest)).decode("ascii"),
                    Metadata={"sha256": digest},
                    Tagging=urlencode(
                        {"Owner": "task-owner", "Task": "Task_367", "Role": "raw-source"}
                    ),
                )
            except ClientError as error:
                code = error.response.get("Error", {}).get("Code")
                status_code = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code not in {"PreconditionFailed", "ConditionalRequestConflict"} and status_code not in {409, 412}:
                    raise
                response = {}
        version_id = response.get("VersionId")
        status = "created"
    else:
        version_id = existing.get("VersionId")
    verified = _verify_remote(
        client,
        bucket=bucket,
        prefix=prefix,
        key=key,
        expected_size=size,
        expected_sha256=digest,
        version_id=version_id,
    )
    verified["_status"] = status
    return verified


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--source-inventory", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise PipelineError(f"refusing to overwrite {args.output}")
        if not 1 <= args.workers <= 16:
            raise PipelineError("--workers must be between 1 and 16")
        inventory = _load_inventory(args.source_inventory)
        plan = {
            "schema_version": "task-367-raw-stage-plan/1",
            "raw_s3_prefix": DEFAULT_CONFIG.raw_s3_prefix,
            "source_inventory_sha256": inventory["source_inventory_sha256"],
            "object_count": inventory["object_count"],
            "total_bytes": inventory["total_bytes"],
            "apply": args.apply,
        }
        if not args.apply:
            write_json(args.output, plan)
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0
        bucket, prefix = _parse_prefix(DEFAULT_CONFIG.raw_s3_prefix)
        client = boto3.client(
            "s3",
            region_name="us-east-2",
            config=Config(max_pool_connections=24, retries={"max_attempts": 10, "mode": "adaptive"}),
        )
        raw_root = args.raw_root.resolve()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            rows = list(
                executor.map(
                    lambda row: _stage_one(
                        client, bucket=bucket, prefix=prefix, raw_root=raw_root, row=row
                    ),
                    inventory["objects"],
                )
            )
        rows.sort(key=lambda row: row["key"])
        statuses = [row.pop("_status") for row in rows]
        receipt = {
            "schema_version": "task-367-s3-head-receipt/1",
            "raw_s3_prefix": DEFAULT_CONFIG.raw_s3_prefix,
            "source_inventory_sha256": inventory["source_inventory_sha256"],
            "object_count": len(rows),
            "total_bytes": sum(row["size_bytes"] for row in rows),
            "created_count": statuses.count("created"),
            "verified_existing_count": statuses.count("verified-existing"),
            "objects": rows,
        }
        write_json(args.output, receipt)
        print(
            json.dumps(
                {key: value for key, value in receipt.items() if key != "objects"},
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except (OSError, ValueError, json.JSONDecodeError, PipelineError, ClientError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
