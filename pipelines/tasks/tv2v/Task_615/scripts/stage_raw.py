#!/usr/bin/env python3
"""Plan or create-only stage Task 615 Raw objects with exact readback."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import sys
from pathlib import Path
from urllib.parse import urlencode, urlparse

try:
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
except ModuleNotFoundError:  # Plan/help remain available before requirements install.
    boto3 = None
    Config = None

    class ClientError(Exception):
        pass


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    AWS_REGION,
    OWNER_GITHUB,
    RAW_PREFIX,
    TASK_ID,
)
from src.pipeline.source import (
    S3_RECEIPT_SCHEMA,
    SourceError,
    validate_source_inventory,
    write_json_create_only,
)

PART_SIZE = 64 * 1024 * 1024
SINGLE_PUT_LIMIT = 5 * 1024 * 1024 * 1024


class StageError(RuntimeError):
    pass


def _load_local_inventory(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    validate_source_inventory(value, require_immutable_s3=False)
    if value.get("state") != "local-prestage":
        raise StageError("Raw staging requires a local-prestage source inventory")
    return value


def _parse_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise StageError("invalid canonical Raw S3 prefix")
    return parsed.netloc, parsed.path.strip("/")


def _missing(error: ClientError) -> bool:
    return (
        error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}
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


def _tags() -> str:
    return urlencode({"Owner": OWNER_GITHUB, "Task": TASK_ID, "Role": "raw-source"})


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
            Tagging=_tags(),
        )
    return response.get("VersionId")


def _put_multipart(client, bucket: str, key: str, path: Path, row: dict) -> str | None:
    created = client.create_multipart_upload(
        Bucket=bucket,
        Key=key,
        ServerSideEncryption="AES256",
        ChecksumAlgorithm="SHA256",
        Metadata={"sha256": row["sha256"]},
        Tagging=_tags(),
    )
    upload_id = created["UploadId"]
    parts = []
    expected_parts = math.ceil(row["size_bytes"] / PART_SIZE)
    try:
        with path.open("rb") as stream:
            part_number = 1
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
                    PartNumber=part_number,
                    Body=payload,
                    ContentLength=len(payload),
                    ChecksumSHA256=checksum,
                )
                parts.append(
                    {
                        "PartNumber": part_number,
                        "ETag": response["ETag"],
                        "ChecksumSHA256": response.get("ChecksumSHA256", checksum),
                    }
                )
                if part_number % 8 == 0 or part_number == expected_parts:
                    uploaded = min(part_number * PART_SIZE, row["size_bytes"])
                    print(
                        f"UPLOAD {key}: {uploaded}/{row['size_bytes']} bytes "
                        f"({part_number}/{expected_parts} parts)",
                        file=sys.stderr,
                        flush=True,
                    )
                part_number += 1
        response = client.complete_multipart_upload(
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": parts},
            IfNoneMatch="*",
        )
        return response.get("VersionId")
    except Exception:
        client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        raise


def _verify(
    client,
    bucket: str,
    prefix: str,
    full_key: str,
    row: dict,
    version_id: str | None,
) -> dict:
    head = _head(client, bucket, full_key, version_id)
    if head is None or not head.get("VersionId"):
        raise StageError(f"staged Raw VersionId is missing: {full_key}")
    observed_version = head["VersionId"]
    if (
        int(head.get("ContentLength", -1)) != row["size_bytes"]
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != row["sha256"]
    ):
        raise StageError(f"staged Raw HEAD differs: {full_key}")
    tags = client.get_object_tagging(
        Bucket=bucket, Key=full_key, VersionId=observed_version
    )
    tag_map = {item["Key"]: item["Value"] for item in tags.get("TagSet", [])}
    if tag_map.get("Owner") != OWNER_GITHUB or tag_map.get("Task") != TASK_ID:
        raise StageError(f"staged Raw tags differ: {full_key}")
    response = client.get_object(
        Bucket=bucket,
        Key=full_key,
        VersionId=observed_version,
        ChecksumMode="ENABLED",
    )
    digest = hashlib.sha256()
    observed_bytes = 0
    next_progress = 1024 * 1024 * 1024
    for chunk in iter(lambda: response["Body"].read(8 * 1024 * 1024), b""):
        digest.update(chunk)
        observed_bytes += len(chunk)
        if observed_bytes >= next_progress or observed_bytes == row["size_bytes"]:
            print(
                f"READBACK {full_key}: {observed_bytes}/{row['size_bytes']} bytes",
                file=sys.stderr,
                flush=True,
            )
            next_progress += 1024 * 1024 * 1024
    if observed_bytes != row["size_bytes"] or digest.hexdigest() != row["sha256"]:
        raise StageError(f"staged Raw exact-VersionId readback differs: {full_key}")
    etag = str(head.get("ETag", "")).strip('"')
    if not etag:
        raise StageError(f"staged Raw ETag is missing: {full_key}")
    return {
        "key": full_key.removeprefix(prefix + "/"),
        "size_bytes": row["size_bytes"],
        "sha256": row["sha256"],
        "version_id": observed_version,
        "etag": etag,
        "checksum_sha256": head.get("ChecksumSHA256"),
        "server_side_encryption": "AES256",
        "owner_tag": OWNER_GITHUB,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--source-inventory", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        inventory = _load_local_inventory(args.source_inventory)
        plan = {
            "schema_version": "task-615-raw-stage-plan/1",
            "apply": args.apply,
            "raw_s3_prefix": RAW_PREFIX,
            "source_inventory_sha256": inventory["source_inventory_sha256"],
            "object_count": inventory["object_count"],
            "total_bytes": inventory["total_bytes"],
        }
        if not args.apply:
            write_json_create_only(args.output, plan)
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0

        if boto3 is None or Config is None:
            raise StageError("--apply requires dependencies from requirements.txt")
        bucket, prefix = _parse_prefix(RAW_PREFIX)
        client = boto3.client(
            "s3",
            region_name=AWS_REGION,
            config=Config(retries={"max_attempts": 10, "mode": "adaptive"}),
        )
        rows = []
        statuses = []
        raw_root = args.raw_root.resolve()
        for row in inventory["objects"]:
            local = raw_root / row["key"]
            if (
                not local.is_file()
                or local.is_symlink()
                or local.stat().st_size != row["size_bytes"]
            ):
                raise StageError(f"local Raw object changed: {row['key']}")
            full_key = f"{prefix}/{row['key']}"
            existing = _head(client, bucket, full_key)
            status = "verified-existing"
            version_id = existing.get("VersionId") if existing else None
            if existing is None:
                try:
                    version_id = (
                        _put_small(client, bucket, full_key, local, row)
                        if row["size_bytes"] <= SINGLE_PUT_LIMIT
                        else _put_multipart(client, bucket, full_key, local, row)
                    )
                    status = "created"
                except ClientError as exc:
                    if not _collision(exc):
                        raise
                    version_id = None
            rows.append(_verify(client, bucket, prefix, full_key, row, version_id))
            statuses.append(status)
        receipt = {
            "schema_version": S3_RECEIPT_SCHEMA,
            "raw_s3_prefix": RAW_PREFIX,
            "source_inventory_sha256": inventory["source_inventory_sha256"],
            "object_count": len(rows),
            "total_bytes": sum(row["size_bytes"] for row in rows),
            "created_count": statuses.count("created"),
            "verified_existing_count": statuses.count("verified-existing"),
            "objects": rows,
        }
        write_json_create_only(args.output, receipt)
    except (
        OSError,
        ValueError,
        SourceError,
        StageError,
        json.JSONDecodeError,
        ClientError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {key: value for key, value in receipt.items() if key != "objects"},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
