#!/usr/bin/env python3
"""Create-only Task_364 Raw S3 ingestion with exact-version readback."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlencode

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import ClientError

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import RAW_S3_PREFIX, TASK_ID
from src.pipeline.raw_inventory import EXPECTED, REQUIRED_TAGS
from src.pipeline.source import RawPaths, audit_raw


def _prefix() -> tuple[str, str]:
    value = RAW_S3_PREFIX.removeprefix("s3://")
    return tuple(value.split("/", 1))


def _head_or_none(client: object, *, bucket: str, key: str) -> dict | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _readback_sha256(
    client: object,
    request: dict[str, str],
    expected_size: int,
) -> str:
    """Hash an exact S3 version through retryable bounded Range reads."""
    chunk_size = 64 * 1024 * 1024
    digest = hashlib.sha256()
    for start in range(0, expected_size, chunk_size):
        end = min(start + chunk_size, expected_size) - 1
        expected_chunk_size = end - start + 1
        for attempt in range(5):
            body = None
            try:
                response = client.get_object(
                    **request,
                    Range=f"bytes={start}-{end}",
                )
                body = response["Body"]
                chunk = body.read()
                if len(chunk) != expected_chunk_size:
                    raise RuntimeError(
                        "short exact-version Range read: "
                        f"{start}-{end}: {len(chunk)} != {expected_chunk_size}"
                    )
                digest.update(chunk)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(min(2**attempt, 8))
            finally:
                if body is not None:
                    body.close()
    return digest.hexdigest()


def _object_tags(client: object, request: dict[str, str]) -> dict[str, str]:
    return {
        item["Key"]: item["Value"]
        for item in client.get_object_tagging(**request)["TagSet"]
    }


def _publish_inventory(
    client: object,
    *,
    bucket: str,
    prefix: str,
    content: bytes,
) -> dict[str, object]:
    digest = hashlib.sha256(content).hexdigest()
    key = f"{prefix}_inventory/raw-s3-inventory-{digest}.json"
    head = _head_or_none(client, bucket=bucket, key=key)
    if head is None:
        response = client.put_object(
            Bucket=bucket,
            Key=key,
            Body=content,
            ContentType="application/json",
            ServerSideEncryption="AES256",
            Metadata={"sha256": digest},
            Tagging=urlencode(REQUIRED_TAGS),
            IfNoneMatch="*",
        )
        version_id = response.get("VersionId")
        status = "created"
    else:
        version_id = head.get("VersionId")
        status = "verified-existing"
    if not isinstance(version_id, str) or not version_id:
        raise RuntimeError("Raw inventory object has no VersionId")
    request = {"Bucket": bucket, "Key": key, "VersionId": version_id}
    version_head = client.head_object(**request)
    tags = _object_tags(client, request)
    readback = _readback_sha256(client, request, len(content))
    if (
        version_head["ContentLength"] != len(content)
        or version_head.get("Metadata", {}).get("sha256") != digest
        or version_head.get("ServerSideEncryption") != "AES256"
        or readback != digest
        or any(tags.get(name) != value for name, value in REQUIRED_TAGS.items())
    ):
        raise RuntimeError("Raw inventory exact-version readback differs")
    return {
        "schema": "task364-raw-inventory-publication/1",
        "inventory_sha256": digest,
        "inventory_bytes": len(content),
        "bucket": bucket,
        "key": key,
        "version_id": version_id,
        "uri": f"s3://{bucket}/{key}?versionId={quote(version_id, safe='')}",
        "etag": version_head["ETag"].strip('"'),
        "readback_sha256": readback,
        "server_side_encryption": version_head.get("ServerSideEncryption"),
        "tags": tags,
        "status": status,
    }


def _ingest_one(
    client: object,
    transfer: TransferConfig,
    *,
    role: str,
    local: Path,
    sha256: str,
    bucket: str,
    key: str,
) -> dict[str, object]:
    size = local.stat().st_size
    head = _head_or_none(client, bucket=bucket, key=key)
    if head is None:
        tags = {**REQUIRED_TAGS, "Dataset": "UAVDT-Benchmark-M"}
        client.upload_file(
            str(local),
            bucket,
            key,
            ExtraArgs={
                "Metadata": {"sha256": sha256, "source-filename": local.name},
                "Tagging": urlencode(tags),
                "ServerSideEncryption": "AES256",
            },
            Config=transfer,
        )
        head = client.head_object(Bucket=bucket, Key=key)
    elif head["ContentLength"] != size or head.get("Metadata", {}).get("sha256") != sha256:
        raise RuntimeError(
            "refusing to overwrite nonmatching existing Raw object: "
            f"s3://{bucket}/{key}"
        )

    version_id = head.get("VersionId")
    if not version_id:
        raise RuntimeError(f"S3 VersionId missing after ingestion: {key}")
    request = {"Bucket": bucket, "Key": key, "VersionId": version_id}
    version_head = client.head_object(**request)
    if version_head["ContentLength"] != size:
        raise RuntimeError(f"exact-version size mismatch: {key}")
    tags = _object_tags(client, request)
    for tag_key, tag_value in REQUIRED_TAGS.items():
        if tags.get(tag_key) != tag_value:
            raise RuntimeError(f"exact-version tag mismatch {tag_key}: {key}")
    readback_sha256 = _readback_sha256(client, request, size)
    if readback_sha256 != sha256:
        raise RuntimeError(f"exact-version readback SHA-256 mismatch: {key}")
    return {
        "role": role,
        "filename": local.name,
        "bucket": bucket,
        "key": key,
        "version_id": version_id,
        "etag": version_head["ETag"].strip('"'),
        "bytes": size,
        "sha256": sha256,
        "readback_sha256": readback_sha256,
        "server_side_encryption": version_head.get("ServerSideEncryption"),
        "tags": tags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-inventory", type=Path, required=True)
    parser.add_argument("--output-publication", type=Path)
    parser.add_argument("--aws-profile")
    args = parser.parse_args()
    publication_path = args.output_publication or args.output_inventory.with_name(
        f"{args.output_inventory.stem}-publication.json"
    )
    if args.output_inventory.exists():
        raise FileExistsError(f"refusing to overwrite inventory: {args.output_inventory}")
    if publication_path.exists():
        raise FileExistsError(f"refusing to overwrite publication: {publication_path}")
    raw = RawPaths(args.raw_root)
    raw.require()
    raw_audit = audit_raw(raw, deep=True)
    session = boto3.Session(profile_name=args.aws_profile) if args.aws_profile else boto3.Session()
    client = session.client("s3")
    identity = session.client("sts").get_caller_identity()["Arn"]
    if not identity.endswith(":user/task-owner"):
        raise RuntimeError(f"unexpected AWS caller identity: {identity}")
    bucket, prefix = _prefix()
    versioning = client.get_bucket_versioning(Bucket=bucket).get("Status")
    if versioning != "Enabled":
        raise RuntimeError(f"bucket versioning is not Enabled: {versioning}")
    transfer = TransferConfig(
        multipart_threshold=64 * 1024 * 1024,
        multipart_chunksize=64 * 1024 * 1024,
        max_concurrency=8,
        use_threads=True,
    )
    jobs = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        for role, filename in EXPECTED.items():
            archive_facts = raw_audit["archives"][filename]
            jobs.append(
                executor.submit(
                    _ingest_one,
                    client,
                    transfer,
                    role=role,
                    local=raw.archives / filename,
                    sha256=archive_facts["sha256"],
                    bucket=bucket,
                    key=f"{prefix}archives/{filename}",
                )
            )
        objects = [job.result() for job in jobs]
    inventory = {
        "schema": "task364-raw-s3-inventory/1",
        "task_id": TASK_ID,
        "dataset": "UAVDT-Benchmark-M",
        "s3_prefix": RAW_S3_PREFIX,
        "aws_caller_arn": identity,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_audit": raw_audit,
        "objects": objects,
    }
    rendered = (
        json.dumps(inventory, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    publication = _publish_inventory(
        client,
        bucket=bucket,
        prefix=prefix,
        content=rendered,
    )
    args.output_inventory.parent.mkdir(parents=True, exist_ok=True)
    publication_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_inventory.with_suffix(args.output_inventory.suffix + ".tmp")
    temporary.write_bytes(rendered)
    temporary.rename(args.output_inventory)
    publication_path.write_text(
        json.dumps(publication, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(inventory, indent=2, sort_keys=True))
    print(json.dumps(publication, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
