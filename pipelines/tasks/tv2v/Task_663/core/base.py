"""Task-local copy of the canonical Metadata 1.2 helpers."""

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


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(_canonical_json(logical_identity).encode("utf-8")).hexdigest()


def _require_keys(value: Any, keys: list[str], *, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must use canonical keys: {', '.join(keys)}")
    return value


def validate_metadata(
    metadata: dict[str, Any], *, sample_id: str | None = None,
    expected_commit: str | None = None, require_1_2: bool = False,
    canonical_order: bool = True,
) -> None:
    del canonical_order
    if not isinstance(metadata, dict) or list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use the canonical top-level fields and order")
    if metadata["schema_version"] != METADATA_SCHEMA_CURRENT:
        raise ValueError("new Task 663 outputs require Metadata 1.2")
    if require_1_2 and metadata["schema_version"] != METADATA_SCHEMA_CURRENT:
        raise ValueError("formal generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal its directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be non-empty")

    task = _require_keys(metadata["task"], ["id", "name", "modality"], field="task")
    if task["modality"] != "v2v" or not task["id"] or not task["name"]:
        raise ValueError("invalid task identity")
    source = _require_keys(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], field="source"
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must be canonical")

    media = _require_keys(metadata["media"], ["input", "target"], field="media")
    for role in ("input", "target"):
        item = _require_keys(
            media[role], ["file", "width", "height", "fps", "num_frames"],
            field=f"media.{role}",
        )
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"invalid canonical {role} filename")
        values = (item["width"], item["height"], item["fps"], item["num_frames"])
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 for v in values):
            raise ValueError(f"invalid metadata.media.{role}")

    pipeline = _require_keys(
        metadata["pipeline"], ["name", "version", "commit"], field="pipeline"
    )
    if not pipeline["name"] or not pipeline["version"] or not FULL_COMMIT.fullmatch(pipeline["commit"]):
        raise ValueError("invalid pipeline provenance")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise ValueError("pipeline commit mismatch")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(metadata["identity"], ["sample_fingerprint"], field="identity")
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("invalid sample fingerprint")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def assert_clean_worktree(repository_root: str | Path) -> None:
    result = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    if result.stdout:
        raise ValueError("formal Validation/Full generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def validate_metadata_set(
    paths: Iterable[str | Path], *, expected_commit: str, require_1_2: bool = True,
) -> dict[str, Any]:
    count = 0
    for item in paths:
        path = Path(item)
        validate_metadata(
            json.loads(path.read_text(encoding="utf-8")),
            sample_id=path.parent.name if path.name == "metadata.json" else None,
            expected_commit=expected_commit, require_1_2=require_1_2,
        )
        count += 1
    if count == 0:
        raise ValueError("metadata set is empty")
    return {
        "schema": "tv2v-metadata-audit/1", "metadata_count": count,
        "expected_commit": expected_commit, "observed_commits": [expected_commit], "valid": True,
    }
