from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
TOP_LEVEL_ORDER = ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical = {"task": metadata["task"], "source": metadata["source"], "optional": metadata["optional"]}
    return hashlib.sha256(_canonical_json(logical).encode("utf-8")).hexdigest()


def _exact(value: Any, keys: list[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must use canonical keys: {', '.join(keys)}")
    return value


def validate_metadata(metadata: dict[str, Any], *, sample_id: str | None = None, expected_commit: str | None = None) -> None:
    if not isinstance(metadata, dict) or list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical Metadata 1.2 top-level order")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal output requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id mismatch")
    task = _exact(metadata["task"], ["id", "name", "modality"], "task")
    if task["modality"] != "v2v" or not task["id"] or not task["name"]:
        raise ValueError("invalid task identity")
    source = _exact(metadata["source"], ["dataset", "split", "sample_id", "uri"], "source")
    if not all(isinstance(v, str) and v for v in source.values()) or not source["uri"].startswith("s3://"):
        raise ValueError("invalid source identity")
    media = _exact(metadata["media"], ["input", "target"], "media")
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _exact(media[role], media_keys, f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError("non-canonical media filename")
        if any(float(item[k]) <= 0 for k in ("width", "height", "fps", "num_frames")):
            raise ValueError("media values must be positive")
    pipeline = _exact(metadata["pipeline"], ["name", "version", "commit"], "pipeline")
    if not FULL_COMMIT.fullmatch(pipeline["commit"]):
        raise ValueError("pipeline.commit must be a full lowercase SHA")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise ValueError("pipeline.commit mismatch")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _exact(metadata["identity"], ["sample_fingerprint"], "identity")
    if not FINGERPRINT.fullmatch(identity["sample_fingerprint"]):
        raise ValueError("invalid sample fingerprint")
    if identity["sample_fingerprint"] != compute_sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"], check=True, capture_output=True, text=True).stdout
    if status:
        raise ValueError("formal Validation/Full generation requires a clean worktree")
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("invalid Git commit")
    return commit
