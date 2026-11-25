"""Vendored Metadata 1.2 provenance validator."""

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
    logical_identity = {key: metadata[key] for key in ("task", "source", "optional")}
    return hashlib.sha256(_canonical_json(logical_identity).encode("utf-8")).hexdigest()


def _require_keys(value: Any, keys: list[str], *, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must contain exactly, in order: {', '.join(keys)}")
    return value


def validate_metadata(metadata: dict[str, Any], *, sample_id: str | None = None,
                      expected_commit: str | None = None, require_1_2: bool = False) -> None:
    if not isinstance(metadata, dict) or list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use the canonical top-level fields and order")
    schema = metadata["schema_version"]
    if schema not in {"1.1", "1.2"} or (require_1_2 and schema != "1.2"):
        raise ValueError("metadata schema is not accepted")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be non-empty")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id differs from sample directory")

    task = _require_keys(metadata["task"], ["id", "name", "modality"], field="task")
    if task["modality"] != "v2v" or not all(isinstance(task[k], str) and task[k] for k in ("id", "name")):
        raise ValueError("invalid metadata.task")
    source = _require_keys(metadata["source"], ["dataset", "split", "sample_id", "uri"], field="source")
    if not all(isinstance(v, str) and v for v in source.values()) or not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("invalid metadata.source")
    media = _require_keys(metadata["media"], ["input", "target"], field="media")
    for role in ("input", "target"):
        item = _require_keys(media[role], ["file", "width", "height", "fps", "num_frames"], field=f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"invalid {role} filename")
        if (not isinstance(item["width"], int) or not isinstance(item["height"], int)
                or not isinstance(item["num_frames"], int) or isinstance(item["fps"], bool)
                or not isinstance(item["fps"], (int, float))
                or min(item["width"], item["height"], item["num_frames"], float(item["fps"])) <= 0):
            raise ValueError(f"invalid metadata.media.{role}")
    pipeline_keys = ["name", "version", "commit"] if schema == "1.2" else ["name", "version"]
    pipeline = _require_keys(metadata["pipeline"], pipeline_keys, field="pipeline")
    if not all(isinstance(pipeline[k], str) and pipeline[k] for k in ("name", "version")):
        raise ValueError("invalid metadata.pipeline")
    if schema == "1.2":
        commit = pipeline["commit"]
        if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
            raise ValueError("pipeline.commit must be a full lowercase SHA")
        if expected_commit is not None and commit != expected_commit:
            raise ValueError("pipeline.commit differs from expected commit")
    elif expected_commit is not None:
        raise ValueError("Metadata 1.1 cannot bind a producing commit")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(metadata["identity"], ["sample_fingerprint"], field="identity")
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("invalid sample_fingerprint")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint differs")


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = str(repository_root)
    status = subprocess.run(["git", "-C", root, "status", "--porcelain=v1", "--untracked-files=all"],
                            check=True, capture_output=True, text=True, encoding="utf-8")
    if status.stdout:
        raise ValueError("formal generation requires a clean worktree")
    result = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True, encoding="utf-8")
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit
