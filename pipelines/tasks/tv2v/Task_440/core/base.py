"""Canonical Metadata 1.2 validation for Task_440."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FULL_DIGEST = re.compile(r"^[0-9a-f]{64}$")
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


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical = {key: metadata[key] for key in ("task", "source", "optional")}
    return hashlib.sha256(canonical_json(logical).encode("utf-8")).hexdigest()


def _exact_object(value: Any, keys: list[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(
            f"metadata.{field} must use exact canonical keys/order: {keys}"
        )
    return value


def validate_metadata(
    metadata: dict[str, Any], *, sample_id: str, expected_commit: str
) -> None:
    if list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use the canonical Metadata 1.2 top-level order")
    if metadata["schema_version"] != "1.2" or metadata["sample_id"] != sample_id:
        raise ValueError("metadata schema/sample identity mismatch")
    task = _exact_object(metadata["task"], ["id", "name", "modality"], "task")
    if task != {
        "id": "Task_440",
        "name": "deformable_object_strain_visualization",
        "modality": "v2v",
    }:
        raise ValueError("metadata task identity mismatch")
    source = _exact_object(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], "source"
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata source fields must be non-empty strings")
    if source["uri"] != f"generator://Task_440/{source['sample_id']}":
        raise ValueError("procedural source URI must bind the candidate ID")
    media = _exact_object(metadata["media"], ["input", "target"], "media")
    for role in ("input", "target"):
        item = _exact_object(
            media[role],
            ["file", "width", "height", "fps", "num_frames"],
            f"media.{role}",
        )
        if item["file"] != f"{role}_video.mp4":
            raise ValueError("canonical media filename mismatch")
        if any(
            float(item[key]) <= 0 for key in ("width", "height", "fps", "num_frames")
        ):
            raise ValueError("media values must be positive")
    pipeline = _exact_object(
        metadata["pipeline"], ["name", "version", "commit"], "pipeline"
    )
    if pipeline["commit"] != expected_commit or not FULL_COMMIT.fullmatch(
        expected_commit
    ):
        raise ValueError("metadata pipeline.commit mismatch")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _exact_object(metadata["identity"], ["sample_fingerprint"], "identity")
    observed = identity["sample_fingerprint"]
    if not isinstance(observed, str) or not FULL_DIGEST.fullmatch(observed):
        raise ValueError("sample fingerprint must be a lowercase SHA-256")
    if observed != compute_sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    if status:
        raise ValueError("formal generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("HEAD is not a full lowercase Git SHA")
    return commit
