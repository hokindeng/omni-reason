"""Frozen Raw manifest validation, candidate identity, and exact-version staging."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

from .acquisition import canonical_bytes, sha256_bytes
from .config import (
    DATASET_NAME,
    EXPECTED_CANDIDATES,
    EXPECTED_NEGATIVE_VIDEOS,
    EXPECTED_POSITIVE_VIDEOS,
    EXPECTED_RAW_PAYLOAD_BYTES,
    PROMPT,
    RAW_BUCKET,
    RAW_MANIFEST_DIGEST,
    RAW_MANIFEST_KEY,
    RAW_MANIFEST_OBJECT_SHA256,
    RAW_MANIFEST_VERSION_ID,
    RAW_PREFIX,
    SOURCE_REVISION,
    SOURCE_TREE_SHA,
    TASK_ID,
    TASK_NAME,
)


HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_manifest(payload: dict[str, Any], *, expected_digest: str) -> None:
    if payload.get("schema_version") != "task501-raw-source-manifest/1":
        raise ValueError("unexpected Task_501 Raw manifest schema")
    digest = payload.get("manifest_digest_sha256")
    if digest != expected_digest or not isinstance(digest, str) or not HEX64.fullmatch(digest):
        raise ValueError("Task_501 Raw manifest digest drift")
    unsigned = dict(payload)
    unsigned.pop("manifest_digest_sha256", None)
    if sha256_bytes(canonical_bytes(unsigned)) != digest:
        raise ValueError("Task_501 Raw manifest logical digest mismatch")
    source = payload.get("source")
    if (
        not isinstance(source, dict)
        or source.get("revision") != SOURCE_REVISION
        or source.get("tree_sha") != SOURCE_TREE_SHA
        or source.get("split") != "train"
    ):
        raise ValueError("Task_501 Raw source identity drift")
    counts = payload.get("counts")
    required_counts = {
        "positive_videos": EXPECTED_POSITIVE_VIDEOS,
        "negative_videos": EXPECTED_NEGATIVE_VIDEOS,
        "candidate_videos": EXPECTED_CANDIDATES,
        "document_objects": 4,
        "raw_payload_objects": EXPECTED_CANDIDATES + 4,
        "raw_payload_bytes": EXPECTED_RAW_PAYLOAD_BYTES,
    }
    if not isinstance(counts, dict) or any(counts.get(key) != value for key, value in required_counts.items()):
        raise ValueError("Task_501 Raw manifest census drift")
    documents = payload.get("documents")
    videos = payload.get("videos")
    if not isinstance(documents, list) or len(documents) != 4:
        raise ValueError("Task_501 source document list drift")
    if not isinstance(videos, list) or len(videos) != EXPECTED_CANDIDATES:
        raise ValueError("Task_501 video list drift")
    identities: set[tuple[str, str]] = set()
    content_identities: set[str] = set()
    for record in documents + videos:
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("key"), str)
            or not record["key"].startswith(RAW_PREFIX)
            or not isinstance(record.get("version_id"), str)
            or not record["version_id"]
            or not isinstance(record.get("bytes"), int)
            or record["bytes"] <= 0
            or not HEX64.fullmatch(str(record.get("sha256", "")))
        ):
            raise ValueError("Task_501 Raw object identity is invalid")
    for record in videos:
        identity = (record.get("label"), record.get("file_name"))
        if identity in identities or identity[0] not in {"negative", "positive"}:
            raise ValueError("Task_501 video identity is duplicate or invalid")
        identities.add(identity)
        if record["sha256"] in content_identities:
            raise ValueError("Task_501 video content identity is duplicate")
        content_identities.add(record["sha256"])
        event = record.get("time_of_event_seconds")
        if (identity[0] == "positive" and (not isinstance(event, (int, float)) or event <= 3.0)) or (
            identity[0] == "negative" and event is not None
        ):
            raise ValueError("Task_501 event-time contract drift")
    if [(item["label"], item["file_name"]) for item in videos] != sorted(identities):
        raise ValueError("Task_501 candidate ordering drift")


def load_raw_manifest(s3: Any) -> dict[str, Any]:
    if not HEX64.fullmatch(RAW_MANIFEST_DIGEST):
        raise ValueError("Task_501 Raw manifest digest has not been pinned")
    if not RAW_MANIFEST_VERSION_ID or RAW_MANIFEST_VERSION_ID.startswith("TO_BE_PINNED"):
        raise ValueError("Task_501 Raw manifest VersionId has not been pinned")
    response = s3.get_object(
        Bucket=RAW_BUCKET, Key=RAW_MANIFEST_KEY, VersionId=RAW_MANIFEST_VERSION_ID,
    )
    encoded = response["Body"].read()
    if sha256_bytes(encoded) != RAW_MANIFEST_OBJECT_SHA256:
        raise ValueError("Task_501 Raw manifest object SHA-256 drift")
    payload = json.loads(encoded)
    validate_manifest(payload, expected_digest=RAW_MANIFEST_DIGEST)
    return payload


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    label: str
    file_name: str
    event_time_seconds: float | None
    annotation: dict[str, str]
    video_record: dict[str, Any]

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.ordinal:06d}"

    @property
    def prompt(self) -> str:
        return PROMPT

    @property
    def source_sample_id(self) -> str:
        return f"{self.label}/{self.file_name}"

    @property
    def source_uri(self) -> str:
        version = quote(self.video_record["version_id"], safe="")
        return f"s3://{RAW_BUCKET}/{self.video_record['key']}?versionId={version}"


def candidates_from_manifest(payload: dict[str, Any]) -> list[Candidate]:
    validate_manifest(payload, expected_digest=payload.get("manifest_digest_sha256", ""))
    result = [
        Candidate(
            ordinal=index,
            label=record["label"],
            file_name=record["file_name"],
            event_time_seconds=record["time_of_event_seconds"],
            annotation=record["annotation"],
            video_record=record,
        )
        for index, record in enumerate(payload["videos"])
    ]
    if len(result) != EXPECTED_CANDIDATES:
        raise ValueError("Task_501 candidate count drift")
    return result


def select_candidates(
    candidates: list[Candidate], *, num_samples: int | None = None,
    selectors: Iterable[int] | None = None,
) -> list[Candidate]:
    if num_samples is not None and selectors is not None:
        raise ValueError("num_samples and selectors are mutually exclusive")
    if num_samples is not None:
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or not 1 <= num_samples <= len(candidates):
            raise ValueError("num_samples must be within the frozen candidate population")
        return candidates[:num_samples]
    if selectors is None:
        return candidates
    requested = list(selectors)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("selectors must be unique and non-empty")
    by_ordinal = {item.ordinal: item for item in candidates}
    if any(value not in by_ordinal for value in requested):
        raise ValueError("selectors contain an unknown zero-based candidate ordinal")
    return [by_ordinal[value] for value in requested]


def _download_exact_version(record: dict[str, Any], destination: Path, s3: Any) -> None:
    response = s3.get_object(
        Bucket=RAW_BUCKET, Key=record["key"], VersionId=record["version_id"],
    )
    digest = hashlib.sha256()
    total = 0
    with destination.open("xb") as handle, response["Body"] as body:
        for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
            handle.write(block)
            digest.update(block)
            total += len(block)
    if total != record["bytes"] or digest.hexdigest() != record["sha256"]:
        raise ValueError(f"exact-version Raw readback mismatch: {record['key']}")


def stage_video(candidate: Candidate, cache_root: Path, s3: Any) -> Path:
    cache_root.mkdir(parents=True, exist_ok=True)
    record = candidate.video_record
    destination = cache_root / f"{record['sha256']}.mp4"
    if destination.exists():
        if not destination.is_file() or destination.stat().st_size != record["bytes"] or sha256_file(destination) != record["sha256"]:
            raise ValueError("staged source identity drift")
        return destination
    descriptor, name = tempfile.mkstemp(prefix=f".{record['sha256'][:12]}-", suffix=".partial", dir=cache_root)
    os.close(descriptor)
    temporary = Path(name)
    temporary.unlink()
    try:
        _download_exact_version(record, temporary, s3)
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.stat().st_size != record["bytes"] or sha256_file(destination) != record["sha256"]:
                raise ValueError("concurrent staged source differs") from None
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def source_summary(payload: dict[str, Any]) -> dict[str, Any]:
    candidates = candidates_from_manifest(payload)
    return {
        "dataset": DATASET_NAME,
        "source_revision": SOURCE_REVISION,
        "candidate_count": len(candidates),
        "positive_count": sum(item.label == "positive" for item in candidates),
        "negative_count": sum(item.label == "negative" for item in candidates),
    }
