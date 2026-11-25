#!/usr/bin/env python3
"""Create-only Raw archival for an exact Task 566 candidate join."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.config import ARCHIVE_SCHEMA, JOIN_SCHEMA, RAW_PREFIX, SOURCE_REVISION  # noqa: E402
from pipeline.source import parse_s3_uri, sha256_file  # noqa: E402

TAGS = {"Owner": "task-owner", "Task": "Task_566"}


def canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def sha256_s3(client: Any, bucket: str, key: str, version_id: str) -> str:
    digest = hashlib.sha256()
    response = client.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    if response.get("VersionId") != version_id:
        raise ValueError("S3 returned a different Raw VersionId")
    body = response["Body"]
    for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
        digest.update(block)
    body.close()
    return digest.hexdigest()


def object_tags(client: Any, bucket: str, key: str, version_id: str) -> dict[str, str]:
    response = client.get_object_tagging(
        Bucket=bucket,
        Key=key,
        VersionId=version_id,
    )
    return {item["Key"]: item["Value"] for item in response["TagSet"]}


def current_object(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response["Error"]["Code"] in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def publish_bytes(
    client: Any,
    bucket: str,
    key: str,
    payload: bytes,
    *,
    content_type: str,
    metadata: dict[str, str],
) -> dict[str, Any]:
    digest = hashlib.sha256(payload).hexdigest()
    expected_metadata = {**metadata, "sha256": digest}
    head = current_object(client, bucket, key)
    if head is None:
        response = client.put_object(
            Bucket=bucket,
            Key=key,
            Body=payload,
            ContentLength=len(payload),
            ContentType=content_type,
            Metadata=expected_metadata,
            Tagging="Owner=task-owner&Task=Task_566",
        )
        version_id = response.get("VersionId")
    else:
        version_id = head.get("VersionId")
        if (
            int(head["ContentLength"]) != len(payload)
            or head.get("Metadata", {}) != expected_metadata
        ):
            raise FileExistsError(f"refusing to overwrite different Raw object: {key}")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"Raw object has no immutable VersionId: {key}")
    if object_tags(client, bucket, key, version_id) != TAGS:
        raise ValueError(f"Raw object tags differ: {key}")
    if sha256_s3(client, bucket, key, version_id) != digest:
        raise ValueError(f"Raw object readback differs: {key}")
    return {
        "key": key,
        "size": len(payload),
        "sha256": digest,
        "version_id": version_id,
    }


def publish_file(
    client: Any,
    bucket: str,
    key: str,
    path: Path,
    *,
    metadata: dict[str, str],
) -> dict[str, Any]:
    digest = sha256_file(path)
    size = path.stat().st_size
    expected_metadata = {**metadata, "sha256": digest}
    head = current_object(client, bucket, key)
    if head is None:
        with path.open("rb") as stream:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=stream,
                ContentLength=size,
                ContentType="video/mp4",
                Metadata=expected_metadata,
                Tagging="Owner=task-owner&Task=Task_566",
            )
        version_id = response.get("VersionId")
    else:
        version_id = head.get("VersionId")
        if (
            int(head["ContentLength"]) != size
            or head.get("Metadata", {}) != expected_metadata
        ):
            raise FileExistsError(f"refusing to overwrite different Raw object: {key}")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"Raw object has no immutable VersionId: {key}")
    if object_tags(client, bucket, key, version_id) != TAGS:
        raise ValueError(f"Raw object tags differ: {key}")
    if sha256_s3(client, bucket, key, version_id) != digest:
        raise ValueError(f"Raw object readback differs: {key}")
    return {"key": key, "size": size, "sha256": digest, "version_id": version_id}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--join", type=Path, required=True)
    parser.add_argument("--selection-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,79}", arguments.selection_name):
        raise ValueError("selection name is not safe for a provenance key")

    join = json.loads(arguments.join.read_text(encoding="utf-8"))
    records = join.get("records", [])
    if join.get("schema_version") != JOIN_SCHEMA:
        raise ValueError("Panda/VideoRefer join schema mismatch")
    if join.get("video_source_revision") != SOURCE_REVISION:
        raise ValueError("VideoRefer source revision drift")
    if join.get("exact_timestamp_matches") != len(records):
        raise ValueError("not every candidate has one exact Panda caption")
    if join.get("full_video_decode_successes") != len(records):
        raise ValueError("not every candidate passed complete source decode")

    client = boto3.client("s3", region_name="us-east-2")
    bucket, raw_root = parse_s3_uri(RAW_PREFIX)
    verified = []
    for record in records:
        path = Path(record["local_path"])
        if path.stat().st_size != record["actual_size"]:
            raise ValueError("local candidate size differs from join")
        if sha256_file(path) != record["sha256"]:
            raise ValueError("local candidate SHA-256 differs from join")
        key = f"{raw_root}/source_media/videorefer-700k/{record['archive_member']}"
        verified.append(
            publish_file(
                client,
                bucket,
                key,
                path,
                metadata={
                    "source-revision": SOURCE_REVISION,
                    "panda-video-id": record["video_id"],
                },
            )
        )

    provenance_root = f"{raw_root}/provenance/{arguments.selection_name}"
    verified.append(
        publish_bytes(
            client,
            bucket,
            f"{provenance_root}_join.json",
            arguments.join.read_bytes(),
            content_type="application/json",
            metadata={"source-revision": SOURCE_REVISION},
        )
    )
    summary = {
        "schema_version": ARCHIVE_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "bucket": bucket,
        "prefix": raw_root + "/",
        "video_source": "DAMO-NLP-SG/VideoRefer-700K",
        "video_source_revision": SOURCE_REVISION,
        "caption_source": "Panda-70M official Training (full) metadata",
        "join_key": "videoID + exact [start, end] timestamp strings",
        "selection_name": arguments.selection_name,
        "source_videos_archived": len(records),
        "exact_caption_matches": join["exact_timestamp_matches"],
        "publisher_desirable_matches": join["publisher_desirable_matches"],
        "full_video_decode_successes": join["full_video_decode_successes"],
        "verified_objects_excluding_this_summary": len(verified),
        "verified_bytes_excluding_this_summary": sum(item["size"] for item in verified),
        "verified": verified,
    }
    payload = canonical_bytes(summary)
    if arguments.output.exists() and arguments.output.read_bytes() != payload:
        raise FileExistsError("refusing to overwrite a different local archive summary")
    if not arguments.output.exists():
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_bytes(payload)
    published_summary = publish_bytes(
        client,
        bucket,
        f"{provenance_root}_raw_archive_summary.json",
        payload,
        content_type="application/json",
        metadata={"source-revision": SOURCE_REVISION},
    )
    print(json.dumps({**summary, "summary_object": published_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
