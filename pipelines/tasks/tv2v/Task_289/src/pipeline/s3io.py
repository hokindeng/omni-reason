"""No-overwrite S3 sample publication and resume validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from botocore.exceptions import ClientError

from core.base import EXPECTED_FILES, sha256_file, validate_metadata
from .config import AWS_OWNER_TAGGING


def parse_s3_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"invalid S3 prefix: {uri}")
    prefix = parsed.path.lstrip("/")
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return parsed.netloc, prefix


def list_sample_objects(s3, bucket: str, prefix: str) -> list[dict[str, Any]]:
    paginator = s3.get_paginator("list_objects_v2")
    return [
        item
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix)
        for item in page.get("Contents", [])
    ]


def require_owner_tag(
    s3, bucket: str, key: str, *, version_id: str | None = None
) -> None:
    arguments = {"Bucket": bucket, "Key": key}
    if version_id:
        arguments["VersionId"] = version_id
    tags = {
        item["Key"]: item["Value"]
        for item in s3.get_object_tagging(**arguments).get("TagSet", [])
    }
    if tags.get("Owner") != "task-owner":
        raise ValueError(f"S3 object lacks Owner=task-owner tag: {key}")


def inspect_s3_sample(
    s3,
    output_prefix: str,
    sample_id: str,
    *,
    expected_commit: str,
) -> dict[str, Any]:
    bucket, root = parse_s3_prefix(output_prefix)
    sample_prefix = f"{root}{sample_id}/"
    objects = list_sample_objects(s3, bucket, sample_prefix)
    if not objects:
        return {"status": "missing", "existing_files": []}
    relative = {item["Key"][len(sample_prefix) :]: item for item in objects}
    extras = sorted(set(relative) - EXPECTED_FILES)
    if extras:
        raise ValueError(f"noncanonical S3 sample objects: {extras}")
    if set(relative) != EXPECTED_FILES:
        return {"status": "partial", "existing_files": sorted(relative)}
    metadata_payload = s3.get_object(
        Bucket=bucket, Key=f"{sample_prefix}metadata.json"
    )["Body"].read()
    prompt_payload = s3.get_object(
        Bucket=bucket, Key=f"{sample_prefix}prompt.txt"
    )["Body"].read()
    metadata = json.loads(metadata_payload)
    validate_metadata(metadata, sample_id=sample_id, expected_commit=expected_commit)
    if not prompt_payload.endswith(b"\n") or prompt_payload.strip() + b"\n" != prompt_payload:
        raise ValueError("S3 prompt bytes are not normalized")
    heads = {}
    for name in sorted(EXPECTED_FILES):
        key = f"{sample_prefix}{name}"
        head = s3.head_object(Bucket=bucket, Key=key)
        require_owner_tag(
            s3, bucket, key, version_id=head.get("VersionId")
        )
        digest = head.get("Metadata", {}).get("sha256")
        if not digest or len(digest) != 64:
            raise ValueError(f"S3 object lacks SHA-256 metadata: {name}")
        heads[name] = {
            "size": int(head["ContentLength"]),
            "sha256": digest,
            "version_id": head.get("VersionId"),
            "etag": head.get("ETag", "").strip('"'),
        }
    return {
        "status": "complete",
        "metadata": metadata,
        "prompt": prompt_payload.decode("utf-8"),
        "objects": heads,
    }


def upload_sample(s3, directory: Path, output_prefix: str) -> dict[str, Any]:
    bucket, root = parse_s3_prefix(output_prefix)
    sample_id = directory.name
    sample_prefix = f"{root}{sample_id}/"
    existing = list_sample_objects(s3, bucket, sample_prefix)
    relative = {item["Key"][len(sample_prefix) :]: item for item in existing}
    extras = sorted(set(relative) - EXPECTED_FILES)
    if extras:
        raise ValueError(f"noncanonical S3 sample objects: {extras}")
    inventory = {}
    for name in sorted(EXPECTED_FILES):
        path = directory / name
        digest = sha256_file(path)
        key = f"{sample_prefix}{name}"
        if name in relative:
            head = s3.head_object(Bucket=bucket, Key=key)
            if int(head["ContentLength"]) != path.stat().st_size or head.get("Metadata", {}).get(
                "sha256"
            ) != digest:
                raise ValueError(f"existing S3 object differs; overwrite refused: {key}")
        else:
            content_type = {
                ".mp4": "video/mp4",
                ".json": "application/json",
                ".txt": "text/plain; charset=utf-8",
            }[path.suffix]
            s3.upload_file(
                str(path),
                bucket,
                key,
                ExtraArgs={
                    "ContentType": content_type,
                    "Metadata": {"sha256": digest, "sample-id": sample_id},
                    "Tagging": AWS_OWNER_TAGGING,
                },
            )
        head = s3.head_object(Bucket=bucket, Key=key)
        require_owner_tag(
            s3, bucket, key, version_id=head.get("VersionId")
        )
        if int(head["ContentLength"]) != path.stat().st_size or head.get("Metadata", {}).get(
            "sha256"
        ) != digest:
            raise ValueError(f"S3 upload verification failed: {key}")
        inventory[name] = {
            "size": int(head["ContentLength"]),
            "sha256": digest,
            "version_id": head.get("VersionId"),
            "etag": head.get("ETag", "").strip('"'),
            "owner_tag": "task-owner",
        }
    final = list_sample_objects(s3, bucket, sample_prefix)
    final_names = {item["Key"][len(sample_prefix) :] for item in final}
    if final_names != EXPECTED_FILES:
        raise ValueError("S3 sample is not exactly four files after upload")
    return {"sample_id": sample_id, "prefix": f"s3://{bucket}/{sample_prefix}", "objects": inventory}


def head_raw_clip(s3, uri: str) -> dict[str, Any]:
    parsed = urlparse(uri)
    try:
        return s3.head_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            raise FileNotFoundError(f"Raw clip is missing: {uri}") from error
        raise


def download_raw_clip(s3, uri: str, destination: Path) -> dict[str, Any]:
    parsed = urlparse(uri)
    head = head_raw_clip(s3, uri)
    destination.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(parsed.netloc, parsed.path.lstrip("/"), str(destination))
    return head
