"""Immutable S3 source-inventory construction for Task 365."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from .annotations import canonical_sha256, sha256_file
from .config import DEFAULT_CONFIG, PipelineConfig

ANNOTATION_NAMES = ("labels.json", "train.json", "validation.json")
EXPECTED_OWNER_TAG = "task-owner"


def _split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def _immutable_record(
    *,
    local_path: Path,
    uri: str,
    client: Any,
) -> dict[str, Any]:
    if not local_path.is_file() or local_path.is_symlink():
        raise FileNotFoundError(local_path)
    bucket, key = _split_s3_uri(uri)
    head = client.head_object(Bucket=bucket, Key=key)
    version_id = head.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"source object has no immutable VersionId: {uri}")
    tags_response = client.get_object_tagging(
        Bucket=bucket,
        Key=key,
        VersionId=version_id,
    )
    tags = {
        item["Key"]: item["Value"]
        for item in tags_response.get("TagSet", [])
        if isinstance(item, dict) and "Key" in item and "Value" in item
    }
    digest = sha256_file(local_path)
    source_digest = head.get("Metadata", {}).get("source-member-sha256")
    if (
        int(head.get("ContentLength", -1)) != local_path.stat().st_size
        or source_digest != digest
        or head.get("ServerSideEncryption") != "AES256"
        or tags.get("Owner") != EXPECTED_OWNER_TAG
    ):
        raise ValueError(f"local/S3 source identity or required controls differ: {uri}")
    return {
        "uri": uri,
        "version_id": version_id,
        "etag": str(head.get("ETag", "")).strip('"'),
        "sha256": digest,
        "size_bytes": local_path.stat().st_size,
        "server_side_encryption": "AES256",
        "owner_tag": EXPECTED_OWNER_TAG,
    }


def build_source_inventory(
    *,
    raw_root: str | Path,
    video_ids: Iterable[str],
    client: Any,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Bind selected local source bytes to exact immutable S3 object versions."""

    config.validate()
    root = Path(raw_root)
    normalized_ids = sorted({str(value) for value in video_ids}, key=int)
    if not normalized_ids or any(not value.isdigit() or int(value) <= 0 for value in normalized_ids):
        raise ValueError("video_ids must contain positive numeric source IDs")
    annotations = []
    for name in ANNOTATION_NAMES:
        annotations.append(
            {
                "name": name,
                **_immutable_record(
                    local_path=root / "labels" / "labels" / name,
                    uri=config.annotation_uri(name),
                    client=client,
                ),
            }
        )
    videos = []
    for video_id in normalized_ids:
        videos.append(
            {
                "video_id": video_id,
                **_immutable_record(
                    local_path=root / "videos" / f"{video_id}.webm",
                    uri=config.source_video_uri(video_id),
                    client=client,
                ),
            }
        )
    inventory: dict[str, Any] = {
        "schema_version": "task-365-source-inventory/1",
        "task": {"id": config.task_id, "name": config.task_name},
        "annotations": annotations,
        "videos": videos,
    }
    inventory["source_inventory_sha256"] = canonical_sha256(inventory)
    return inventory
