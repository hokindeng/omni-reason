"""Canonical Metadata 1.2 helpers used by Task 370."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any


FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FULL_SHA256 = re.compile(r"^[0-9a-f]{64}$")
TOP_LEVEL_ORDER = [
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    """Hash logical sample identity while excluding producing-code provenance."""
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(_canonical_json(logical_identity).encode("utf-8")).hexdigest()


def _require_exact_object(
    value: Any,
    keys: list[str],
    *,
    field: str,
) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must use exactly this order: {', '.join(keys)}")
    return value


def validate_metadata(
    metadata: dict[str, Any],
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
) -> None:
    if not isinstance(metadata, dict) or list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must contain the canonical Metadata 1.2 fields in order")
    if metadata["schema_version"] != "1.2":
        raise ValueError("Task 370 generation requires Metadata 1.2")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be non-empty")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id differs from the sample directory")

    task = _require_exact_object(metadata["task"], ["id", "name", "modality"], field="task")
    if task["modality"] != "v2v" or not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValueError("metadata.task is invalid")

    source = _require_exact_object(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], field="source"
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")

    media = _require_exact_object(metadata["media"], ["input", "target"], field="media")
    for role in ("input", "target"):
        item = _require_exact_object(
            media[role], ["file", "width", "height", "fps", "num_frames"], field=f"media.{role}"
        )
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        values = (item["width"], item["height"], item["fps"], item["num_frames"])
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 for value in values):
            raise ValueError(f"metadata.media.{role} contains invalid media values")

    pipeline = _require_exact_object(
        metadata["pipeline"], ["name", "version", "commit"], field="pipeline"
    )
    if not all(isinstance(pipeline[key], str) and pipeline[key] for key in ("name", "version")):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    if not isinstance(pipeline["commit"], str) or not FULL_COMMIT.fullmatch(pipeline["commit"]):
        raise ValueError("metadata.pipeline.commit must be a full lowercase Git SHA")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise ValueError("metadata.pipeline.commit differs from the expected generation commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_exact_object(
        metadata["identity"], ["sample_fingerprint"], field="identity"
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FULL_SHA256.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint differs from task/source/optional")


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if status.stdout:
        raise ValueError("formal generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit
