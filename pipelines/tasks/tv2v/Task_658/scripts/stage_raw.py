#!/usr/bin/env python3
"""Plan or create-only stage Task 658 Raw shards with exact readback."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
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

from src.pipeline.config import DEFAULT_CONFIG, SOURCE_SHARDS
from src.pipeline.source import PipelineError, canonical_sha256, write_json

PART_SIZE = 64 * 1024 * 1024
SINGLE_PUT_LIMIT = 5 * 1024 * 1024 * 1024


def _load_inventory(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    unsigned = {
        key: item for key, item in value.items() if key != "source_inventory_sha256"
    }
    rows = value.get("objects")
    if (
        value.get("schema_version") != "task-658-source-inventory/1"
        or value.get("state") != "local-prestage"
        or value.get("raw_s3_prefix") != DEFAULT_CONFIG.raw_s3_prefix
        or value.get("object_count") != len(SOURCE_SHARDS)
        or value.get("source_inventory_sha256") != canonical_sha256(unsigned)
        or not isinstance(rows, list)
        or [row.get("key") for row in rows]
        != [item.name for item in SOURCE_SHARDS]
    ):
        raise PipelineError("local source inventory contract differs")
    return value


def _parse_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise PipelineError("invalid canonical Raw S3 prefix")
    return parsed.netloc, parsed.path.strip("/")


def _missing(error: ClientError) -> bool:
    return (
        error.response.get("Error", {}).get("Code")
        in {"404", "NoSuchKey", "NotFound"}
        or error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404
    )


def _collision(error: ClientError) -> bool:
    return error.response.get("Error", {}).get("Code") in {
        "PreconditionFailed",
        "ConditionalRequestConflict",
    } or error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") in {
        409,
        412,
    }


def _head(client, bucket: str, key: str, version_id: str | None = None) -> dict | None:
    request = {"Bucket": bucket, "Key": key, "ChecksumMode": "ENABLED"}
    if version_id:
        request["VersionId"] = version_id
    try:
        return client.head_object(**request)
    except ClientError as exc:
        if _missing(exc):
            return None
        raise


def _put_small(client, bucket: str, key: str, path: Path, row: dict) -> str | None:
    checksum = base64.b64encode(bytes.fromhex(row["sha256"])).decode("ascii")
    with path.open("rb") as stream:
        response = client.put_object(
            Bucket=bucket,
            Key=key,
            Body=stream,
            ContentLength=row["size_bytes"],
            IfNoneMatch="*",
            ServerSideEncryption="AES256",
            ChecksumSHA256=checksum,
            Metadata={"sha256": row["sha256"]},
            Tagging=urlencode(
                {"Owner": "human-reviewer", "Task": "Task_658", "Role": "raw-source"}
            ),
        )
    return response.get("VersionId")


def _put_multipart(
    client, bucket: str, key: str, path: Path, row: dict
) -> str | None:
    created = client.create_multipart_upload(
        Bucket=bucket,
        Key=key,
        ServerSideEncryption="AES256",
        ChecksumAlgorithm="SHA256",
        Metadata={"sha256": row["sha256"]},
        Tagging=urlencode(
            {"Owner": "human-reviewer", "Task": "Task_658", "Role": "raw-source"}
        ),
    )
    upload_id = created["UploadId"]
    parts = []
    try:
        with path.open("rb") as stream:
            number = 1
            while True:
                payload = stream.read(PART_SIZE)
                if not payload:
                    break
                checksum = base64.b64encode(hashlib.sha256(payload).digest()).decode(
                    "ascii"
                )
                response = client.upload_part(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=number,
                    Body=payload,
                    ContentLength=len(payload),
                    ChecksumSHA256=checksum,
                )
                parts.append(
                    {
                        "PartNumber": number,
                        "ETag": response["ETag"],
                        "ChecksumSHA256": response.get("ChecksumSHA256", checksum),
                    }
                )
                number += 1
        response = client.complete_multipart_upload(
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": parts},
            IfNoneMatch="*",
        )
        return response.get("VersionId")
    except BaseException:
        client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        raise


def _verify(
    client, bucket: str, prefix: str, key: str, row: dict, version_id: str | None
) -> dict:
    head = _head(client, bucket, key, version_id)
    if head is None or not head.get("VersionId"):
        raise PipelineError(f"staged Raw VersionId is missing: {key}")
    observed_version = head["VersionId"]
    if (
        int(head.get("ContentLength", -1)) != row["size_bytes"]
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != row["sha256"]
    ):
        raise PipelineError(f"staged Raw HEAD differs: {key}")
    tags = client.get_object_tagging(
        Bucket=bucket, Key=key, VersionId=observed_version
    )
    tag_map = {item["Key"]: item["Value"] for item in tags.get("TagSet", [])}
    if (
        tag_map.get("Owner") != "human-reviewer"
        or tag_map.get("Task") != "Task_658"
        or tag_map.get("Role") != "raw-source"
    ):
        raise PipelineError(f"staged Raw tags differ: {key}")
    response = client.get_object(
        Bucket=bucket, Key=key, VersionId=observed_version, ChecksumMode="ENABLED"
    )
    digest = hashlib.sha256()
    observed_bytes = 0
    for chunk in iter(lambda: response["Body"].read(8 * 1024 * 1024), b""):
        digest.update(chunk)
        observed_bytes += len(chunk)
    if observed_bytes != row["size_bytes"] or digest.hexdigest() != row["sha256"]:
        raise PipelineError(f"staged Raw exact-VersionId readback differs: {key}")
    etag = str(head.get("ETag", "")).strip('"')
    if not etag:
        raise PipelineError(f"staged Raw ETag is missing: {key}")
    return {
        "key": key.removeprefix(prefix + "/"),
        "size_bytes": row["size_bytes"],
        "sha256": row["sha256"],
        "version_id": observed_version,
        "etag": etag,
        "checksum_sha256": head.get("ChecksumSHA256"),
        "server_side_encryption": "AES256",
        "owner_tag": "human-reviewer",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--source-inventory", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        inventory = _load_inventory(args.source_inventory)
        if args.workers < 1 or args.workers > 4:
            raise PipelineError("--workers must be in 1..4")
        plan = {
            "schema_version": "task-658-raw-stage-plan/1",
            "apply": args.apply,
            "raw_s3_prefix": DEFAULT_CONFIG.raw_s3_prefix,
            "source_inventory_sha256": inventory["source_inventory_sha256"],
            "object_count": inventory["object_count"],
            "total_bytes": inventory["total_bytes"],
        }
        if not args.apply:
            write_json(args.output, plan)
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0

        bucket, prefix = _parse_prefix(DEFAULT_CONFIG.raw_s3_prefix)
        client = boto3.client(
            "s3",
            region_name="us-east-2",
            config=Config(
                max_pool_connections=max(10, args.workers * 4),
                retries={"max_attempts": 10, "mode": "adaptive"},
            ),
        )

        def stage(row: dict) -> tuple[dict, str]:
            local = args.raw_root.resolve() / row["key"]
            if (
                not local.is_file()
                or local.is_symlink()
                or local.stat().st_size != row["size_bytes"]
            ):
                raise PipelineError(f"local Raw object changed: {row['key']}")
            key = f"{prefix}/{row['key']}"
            existing = _head(client, bucket, key)
            status = "verified-existing"
            version_id = existing.get("VersionId") if existing else None
            if existing is None:
                try:
                    version_id = (
                        _put_small(client, bucket, key, local, row)
                        if row["size_bytes"] <= SINGLE_PUT_LIMIT
                        else _put_multipart(client, bucket, key, local, row)
                    )
                    status = "created"
                except ClientError as exc:
                    if not _collision(exc):
                        raise
                    version_id = None
            return _verify(client, bucket, prefix, key, row, version_id), status

        if args.workers == 1:
            staged = list(map(stage, inventory["objects"]))
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.workers
            ) as executor:
                staged = list(executor.map(stage, inventory["objects"]))
        rows = [row for row, _ in staged]
        statuses = [status for _, status in staged]

        receipt = {
            "schema_version": "task-658-s3-head-receipt/1",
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
    except (OSError, ValueError, json.JSONDecodeError, ClientError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
