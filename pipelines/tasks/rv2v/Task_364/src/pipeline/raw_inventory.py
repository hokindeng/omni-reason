"""Immutable Task_364 Raw inventory validation."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote

from .config import (
    ANNOTATION_ARCHIVE,
    ATTRIBUTE_ARCHIVE,
    FRAME_ARCHIVE,
    RAW_S3_PREFIX,
    TASK_ID,
)
from .source import RawPaths, sha256_file


EXPECTED = {
    "frames": FRAME_ARCHIVE,
    "annotations": ANNOTATION_ARCHIVE,
    "attributes": ATTRIBUTE_ARCHIVE,
}
REQUIRED_TAGS = {"Owner": "task-owner", "Task": TASK_ID, "Stage": "Raw"}


def load_raw_inventory(path: Path) -> dict[str, object]:
    inventory = json.loads(path.read_text(encoding="utf-8"))
    if inventory.get("schema") != "task364-raw-s3-inventory/1":
        raise ValueError("unexpected Raw inventory schema")
    if inventory.get("task_id") != TASK_ID:
        raise ValueError("Raw inventory Task ID mismatch")
    if inventory.get("s3_prefix") != RAW_S3_PREFIX:
        raise ValueError("Raw inventory S3 prefix mismatch")
    objects = inventory.get("objects")
    if not isinstance(objects, list) or len(objects) != len(EXPECTED):
        raise ValueError("Raw inventory must contain exactly three objects")
    by_role = {item.get("role"): item for item in objects if isinstance(item, dict)}
    if set(by_role) != set(EXPECTED):
        raise ValueError("Raw inventory roles differ from the frozen source set")
    prefix = RAW_S3_PREFIX.removeprefix("s3://")
    bucket, key_prefix = prefix.split("/", 1)
    for role, filename in EXPECTED.items():
        item = by_role[role]
        expected_key = f"{key_prefix}archives/{filename}"
        if item.get("bucket") != bucket or item.get("key") != expected_key:
            raise ValueError(f"Raw inventory S3 identity mismatch for {role}")
        if item.get("filename") != filename:
            raise ValueError(f"Raw inventory filename mismatch for {role}")
        if not isinstance(item.get("bytes"), int) or item["bytes"] <= 0:
            raise ValueError(f"Raw inventory byte count invalid for {role}")
        sha256 = item.get("sha256")
        if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ValueError(f"Raw inventory SHA-256 invalid for {role}")
        version_id = item.get("version_id")
        if not isinstance(version_id, str) or not version_id:
            raise ValueError(f"Raw inventory VersionId missing for {role}")
        if item.get("readback_sha256") != sha256:
            raise ValueError(f"Raw inventory lacks exact readback proof for {role}")
        if item.get("server_side_encryption") != "AES256":
            raise ValueError(f"Raw inventory encryption mismatch for {role}")
        recorded_tags = item.get("tags")
        if not isinstance(recorded_tags, dict):
            raise ValueError(f"Raw inventory tags missing for {role}")
        for key, value in REQUIRED_TAGS.items():
            if recorded_tags.get(key) != value:
                raise ValueError(f"Raw inventory tag {key} mismatch for {role}")
    return inventory


def object_by_role(inventory: dict[str, object], role: str) -> dict[str, object]:
    for item in inventory["objects"]:
        if item["role"] == role:
            return item
    raise KeyError(role)


def archive_uri(inventory: dict[str, object], role: str) -> str:
    item = object_by_role(inventory, role)
    return (
        f"s3://{item['bucket']}/{item['key']}"
        f"?versionId={quote(str(item['version_id']), safe='')}"
    )


def frame_archive_uri(inventory: dict[str, object]) -> str:
    return archive_uri(inventory, "frames")


def verify_local_raw(inventory: dict[str, object], raw: RawPaths) -> None:
    raw.require()
    for role, filename in EXPECTED.items():
        item = object_by_role(inventory, role)
        local = raw.archives / filename
        if local.stat().st_size != item["bytes"]:
            raise ValueError(f"local Raw byte count mismatch for {role}")
        if sha256_file(local) != item["sha256"]:
            raise ValueError(f"local Raw SHA-256 mismatch for {role}")


def verify_s3_raw(inventory: dict[str, object], client: object | None = None) -> None:
    if client is None:
        import boto3

        client = boto3.client("s3")
    for role in EXPECTED:
        item = object_by_role(inventory, role)
        request = {
            "Bucket": item["bucket"],
            "Key": item["key"],
            "VersionId": item["version_id"],
        }
        head = client.head_object(**request)
        if head["ContentLength"] != item["bytes"]:
            raise ValueError(f"S3 Raw byte count mismatch for {role}")
        if head.get("Metadata", {}).get("sha256") != item["sha256"]:
            raise ValueError(f"S3 Raw SHA-256 metadata mismatch for {role}")
        if head.get("VersionId") != item["version_id"]:
            raise ValueError(f"S3 Raw VersionId mismatch for {role}")
        if head.get("ETag", "").strip('"') != item.get("etag"):
            raise ValueError(f"S3 Raw ETag mismatch for {role}")
        if head.get("ServerSideEncryption") != "AES256":
            raise ValueError(f"S3 Raw encryption mismatch for {role}")
        tags = {
            entry["Key"]: entry["Value"]
            for entry in client.get_object_tagging(**request)["TagSet"]
        }
        for key, value in REQUIRED_TAGS.items():
            if tags.get(key) != value:
                raise ValueError(f"S3 Raw tag {key} mismatch for {role}")


def verify_inventory_publication(
    publication_path: Path,
    inventory_path: Path,
    client: object | None = None,
) -> dict[str, object]:
    publication = json.loads(publication_path.read_text(encoding="utf-8"))
    if publication.get("schema") != "task364-raw-inventory-publication/1":
        raise ValueError("unexpected Raw inventory publication schema")
    content = inventory_path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if (
        publication.get("inventory_sha256") != digest
        or publication.get("readback_sha256") != digest
        or publication.get("inventory_bytes") != len(content)
        or publication.get("server_side_encryption") != "AES256"
    ):
        raise ValueError("Raw inventory publication identity mismatch")
    version_id = publication.get("version_id")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError("Raw inventory publication VersionId missing")
    tags = publication.get("tags")
    if not isinstance(tags, dict) or any(
        tags.get(name) != value for name, value in REQUIRED_TAGS.items()
    ):
        raise ValueError("Raw inventory publication tags mismatch")
    prefix = RAW_S3_PREFIX.removeprefix("s3://")
    expected_bucket, expected_prefix = prefix.split("/", 1)
    expected_key = f"{expected_prefix}_inventory/raw-s3-inventory-{digest}.json"
    expected_uri = (
        f"s3://{expected_bucket}/{expected_key}"
        f"?versionId={quote(version_id, safe='')}"
    )
    if (
        publication.get("bucket") != expected_bucket
        or publication.get("key") != expected_key
        or publication.get("uri") != expected_uri
    ):
        raise ValueError("Raw inventory publication S3 identity mismatch")
    if client is None:
        import boto3

        client = boto3.client("s3")
    request = {
        "Bucket": publication["bucket"],
        "Key": publication["key"],
        "VersionId": publication["version_id"],
    }
    head = client.head_object(**request)
    if (
        head["ContentLength"] != len(content)
        or head.get("Metadata", {}).get("sha256") != digest
        or head.get("VersionId") != publication["version_id"]
        or head.get("ETag", "").strip('"') != publication.get("etag")
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise ValueError("Raw inventory published S3 head mismatch")
    live_tags = {
        item["Key"]: item["Value"]
        for item in client.get_object_tagging(**request)["TagSet"]
    }
    if any(live_tags.get(name) != value for name, value in REQUIRED_TAGS.items()):
        raise ValueError("Raw inventory published S3 tags mismatch")
    body = client.get_object(**request)["Body"]
    try:
        observed = hashlib.sha256(body.read()).hexdigest()
    finally:
        body.close()
    if observed != digest:
        raise ValueError("Raw inventory published S3 readback mismatch")
    return publication
