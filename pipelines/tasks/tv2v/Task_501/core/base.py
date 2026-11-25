"""Minimal vendored Metadata 1.2 provenance helpers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any


FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
TOP_LEVEL_ORDER = [
    "schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"
]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(_canonical_json(logical).encode("utf-8")).hexdigest()


def _object(value: Any, keys: list[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must use exactly this order: {', '.join(keys)}")
    return value


def validate_metadata(
    metadata: dict[str, Any], *, sample_id: str | None = None,
    expected_commit: str | None = None, require_1_2: bool = False,
) -> None:
    if not isinstance(metadata, dict) or list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use the canonical shared fields and order")
    if metadata["schema_version"] != "1.2":
        raise ValueError("Task_501 requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the directory name")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be non-empty")
    task = _object(metadata["task"], ["id", "name", "modality"], "task")
    if task["modality"] != "v2v" or not task["id"] or not task["name"]:
        raise ValueError("invalid task identity")
    source = _object(metadata["source"], ["dataset", "split", "sample_id", "uri"], "source")
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("source fields must be non-empty strings")
    if not source["uri"].startswith("s3://"):
        raise ValueError("source.uri must be an s3:// URI")
    media = _object(metadata["media"], ["input", "target"], "media")
    for role in ("input", "target"):
        item = _object(media[role], ["file", "width", "height", "fps", "num_frames"], f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError("non-canonical media filename")
        values = [item["width"], item["height"], item["fps"], item["num_frames"]]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 for value in values):
            raise ValueError("media values must be positive numbers")
    pipeline = _object(metadata["pipeline"], ["name", "version", "commit"], "pipeline")
    if not pipeline["name"] or not pipeline["version"] or not FULL_COMMIT.fullmatch(pipeline["commit"]):
        raise ValueError("invalid pipeline provenance")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise ValueError("pipeline.commit differs from the producing commit")
    if require_1_2 and metadata["schema_version"] != "1.2":
        raise ValueError("new generation requires Metadata 1.2")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("optional must be an object")
    identity = _object(metadata["identity"], ["sample_fingerprint"], "identity")
    if not FINGERPRINT.fullmatch(identity["sample_fingerprint"]):
        raise ValueError("invalid sample fingerprint")
    if identity["sample_fingerprint"] != compute_sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    if status.stdout:
        raise ValueError("formal generation requires a clean worktree")
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("HEAD is not a full lowercase commit SHA")
    return commit
