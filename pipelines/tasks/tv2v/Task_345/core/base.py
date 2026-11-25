"""Canonical Metadata 1.2 provenance validation shared by Task 345."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable

METADATA_SCHEMA_CURRENT = "1.2"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
TOP_LEVEL_ORDER = [
    "schema_version", "sample_id", "task", "source", "media",
    "pipeline", "optional", "identity",
]


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    return canonical_sha256({
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    })


def _require_keys(
    value: Any, keys: list[str], *, field: str, canonical_order: bool,
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"metadata.{field} must contain exactly {', '.join(keys)}")
    if canonical_order and list(value) != keys:
        raise ValueError(f"metadata.{field} has non-canonical key order")
    return value


def validate_metadata(
    metadata: dict[str, Any], *, sample_id: str | None = None,
    expected_commit: str | None = None, canonical_order: bool = True,
) -> None:
    if not isinstance(metadata, dict) or set(metadata) != set(TOP_LEVEL_ORDER):
        raise ValueError("metadata must contain the canonical shared fields")
    if canonical_order and list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level order")
    if metadata["schema_version"] != METADATA_SCHEMA_CURRENT:
        raise ValueError("new formal generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be a non-empty string")

    task = _require_keys(metadata["task"], ["id", "name", "modality"],
                         field="task", canonical_order=canonical_order)
    if task["modality"] != "v2v" or not all(
        isinstance(task[key], str) and task[key] for key in ("id", "name")
    ):
        raise ValueError("metadata.task identity is invalid")
    source = _require_keys(
        metadata["source"], ["dataset", "split", "sample_id", "uri"],
        field="source", canonical_order=canonical_order,
    )
    if not all(isinstance(item, str) and item for item in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith("s3://"):
        raise ValueError("metadata.source.uri must use s3://")

    media = _require_keys(metadata["media"], ["input", "target"],
                          field="media", canonical_order=canonical_order)
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_keys(media[role], media_keys, field=f"media.{role}",
                             canonical_order=canonical_order)
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        numeric = (item["width"], item["height"], item["fps"], item["num_frames"])
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or value <= 0 for value in numeric):
            raise ValueError(f"metadata.media.{role} values must be positive")

    pipeline = _require_keys(
        metadata["pipeline"], ["name", "version", "commit"],
        field="pipeline", canonical_order=canonical_order,
    )
    if not all(isinstance(pipeline[key], str) and pipeline[key]
               for key in ("name", "version")):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    if not isinstance(pipeline["commit"], str) or not FULL_COMMIT.fullmatch(
        pipeline["commit"]
    ):
        raise ValueError("metadata.pipeline.commit must be a full lowercase SHA")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise ValueError("metadata.pipeline.commit differs from producing commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(metadata["identity"], ["sample_fingerprint"],
                             field="identity", canonical_order=canonical_order)
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match logical identity")


def assert_clean_worktree(repository_root: str | Path) -> None:
    result = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1",
         "--untracked-files=all"], check=True, capture_output=True, text=True,
    )
    if result.stdout:
        raise ValueError("formal generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"], check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def validate_metadata_set(paths: Iterable[str | Path], *, expected_commit: str) -> dict[str, Any]:
    commits: set[str] = set()
    count = 0
    for item in paths:
        path = Path(item)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=path.parent.name,
                          expected_commit=expected_commit)
        commits.add(metadata["pipeline"]["commit"])
        count += 1
    if count == 0 or commits != {expected_commit}:
        raise ValueError("metadata set is empty or contains mixed commits")
    return {"schema": "tv2v-metadata-audit/1", "metadata_count": count,
            "expected_commit": expected_commit, "observed_commits": sorted(commits),
            "valid": True}
