"""Source reconciliation, screening binding, and exact-version S3 reads."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import boto3

from .config import (
    ARCHIVE_SCHEMA,
    INVENTORY_SCHEMA,
    JOIN_SCHEMA,
    RAW_PREFIX,
    SCREENING_SCHEMA,
    SOURCE_REVISION,
    normalize_caption,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_s3_uri(uri: str) -> tuple[str, str]:
    match = re.fullmatch(r"s3://([^/]+)/(.+?)/?", uri)
    if not match:
        raise ValueError(f"invalid S3 URI: {uri}")
    return match.group(1), match.group(2).rstrip("/")


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _screening_map(
    path: Path | None,
) -> tuple[dict[str, dict[str, Any]], str | None, dict[str, Any] | None]:
    if path is None:
        return {}, None, None
    screening = _load_json(path)
    if screening.get("schema_version") != SCREENING_SCHEMA:
        raise ValueError("source-text screening schema mismatch")
    result: dict[str, dict[str, Any]] = {}
    for record in screening.get("records", []):
        digest = record.get("sha256")
        disposition = record.get("disposition")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("screening record has invalid SHA-256")
        if disposition not in {"clear", "exclude_burned_text"}:
            raise ValueError("screening disposition is not supported")
        if digest in result:
            raise ValueError("duplicate source-text screening identity")
        result[digest] = record
    return result, sha256_file(path), screening


def build_inventory(
    join_path: Path,
    archive_path: Path,
    *,
    screening_path: Path | None = None,
    allow_unscreened_smoke: bool = False,
    s3_client: Any | None = None,
) -> dict[str, Any]:
    join = _load_json(join_path)
    archive = _load_json(archive_path)
    if join.get("schema_version") != JOIN_SCHEMA:
        raise ValueError("Panda/VideoRefer join schema mismatch")
    if archive.get("schema_version") != ARCHIVE_SCHEMA:
        raise ValueError("Raw archive schema mismatch")
    if join.get("video_source_revision") != SOURCE_REVISION:
        raise ValueError("VideoRefer source revision drift")
    if join.get("exact_timestamp_matches") != join.get("extracted_count"):
        raise ValueError("not every retained video has one exact Panda caption")
    verified = {
        record["key"]: record
        for record in archive.get("verified", [])
        if record["key"].endswith(".mp4")
    }
    join_sha256 = sha256_file(join_path)
    archive_sha256 = sha256_file(archive_path)
    screening, screening_sha256, screening_root = _screening_map(screening_path)
    if screening_root is not None and (
        screening_root.get("join_sha256") != join_sha256
        or screening_root.get("archive_sha256") != archive_sha256
    ):
        raise ValueError("source-text screening does not bind these Raw manifests")
    client = s3_client or boto3.client("s3")
    raw_bucket, raw_root = parse_s3_uri(RAW_PREFIX)
    candidates: list[dict[str, Any]] = []
    for source in join.get("records", []):
        member = source["archive_member"]
        key = f"{raw_root}/source_media/videorefer-700k/{member}"
        archived = verified.get(key)
        if archived is None:
            raise ValueError(
                f"joined source is absent from verified Raw archive: {member}"
            )
        if (
            source["sha256"] != archived["sha256"]
            or source["actual_size"] != archived["size"]
        ):
            raise ValueError(
                f"joined source differs from verified Raw archive: {member}"
            )
        head = client.head_object(Bucket=raw_bucket, Key=key)
        if int(head["ContentLength"]) != archived["size"]:
            raise ValueError(
                f"current Raw size differs from verified archive: {member}"
            )
        version_id = head.get("VersionId")
        if not isinstance(version_id, str) or not version_id:
            raise ValueError(f"Raw source has no immutable VersionId: {member}")
        metadata_match = source["metadata_match"]
        caption = normalize_caption(metadata_match["caption"])
        screened = screening.get(archived["sha256"])
        desirable = metadata_match["desirable_filtering"] == "desirable"
        exclusion_reasons: list[str] = []
        if not desirable:
            exclusion_reasons.append(
                f"publisher_filter:{metadata_match['desirable_filtering']}"
            )
        if screened and screened["disposition"] == "exclude_burned_text":
            exclusion_reasons.append("source_burned_text_overlay")
        if desirable and screened is None and not allow_unscreened_smoke:
            exclusion_reasons.append("source_text_screening_pending")
        eligible = desirable and (
            (screened is not None and screened["disposition"] == "clear")
            or allow_unscreened_smoke
        )
        candidates.append(
            {
                "archive_member": member,
                "video_id": source["video_id"],
                "source_start": source["source_start"],
                "source_end": source["source_end"],
                "caption": caption,
                "caption_characters": len(caption),
                "matching_score": metadata_match["matching_score"],
                "desirable_filtering": metadata_match["desirable_filtering"],
                "metadata_row_number": metadata_match["metadata_row_number"],
                "clip_index": metadata_match["clip_index"],
                "source": {
                    "bucket": raw_bucket,
                    "key": key,
                    "version_id": version_id,
                    "bytes": archived["size"],
                    "sha256": archived["sha256"],
                },
                "probe": source["probe"],
                "screening": screened,
                "formal_eligible": bool(
                    desirable
                    and screened is not None
                    and screened["disposition"] == "clear"
                ),
                "eligible": eligible,
                "exclusion_reasons": exclusion_reasons,
            }
        )
    candidates.sort(
        key=lambda record: (
            record["video_id"],
            record["source_start"],
            record["source_end"],
            record["archive_member"],
        )
    )
    eligible_records = [record for record in candidates if record["eligible"]]
    for ordinal, record in enumerate(eligible_records):
        record["ordinal"] = ordinal
    return {
        "schema_version": INVENTORY_SCHEMA,
        "source_revision": SOURCE_REVISION,
        "raw_prefix": RAW_PREFIX,
        "join_sha256": join_sha256,
        "archive_sha256": archive_sha256,
        "screening_sha256": screening_sha256,
        "smoke_allows_unscreened": allow_unscreened_smoke,
        "candidate_count": len(candidates),
        "eligible_count": len(eligible_records),
        "formal_eligible_count": sum(
            1 for record in candidates if record["formal_eligible"]
        ),
        "exclusion_count": len(candidates) - len(eligible_records),
        "candidates": candidates,
    }


def read_exact_source(
    record: dict[str, Any], destination: Path, *, s3_client: Any | None = None
) -> None:
    source = record["source"]
    client = s3_client or boto3.client("s3")
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = client.get_object(
        Bucket=source["bucket"],
        Key=source["key"],
        VersionId=source["version_id"],
    )
    observed_version = response.get("VersionId")
    if observed_version != source["version_id"]:
        raise ValueError("S3 returned a different source VersionId")
    with destination.open("xb") as stream:
        shutil.copyfileobj(response["Body"], stream, length=1024 * 1024)
    if destination.stat().st_size != source["bytes"]:
        raise ValueError("downloaded source size mismatch")
    if sha256_file(destination) != source["sha256"]:
        raise ValueError("downloaded source SHA-256 mismatch")
