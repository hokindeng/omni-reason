"""Minimal Metadata 1.2 fingerprint and validation helpers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(_canonical_json(logical_identity).encode()).hexdigest()


def validate_metadata(metadata: dict[str, Any], *, sample_id: str, expected_commit: str) -> None:
    expected_top = [
        "schema_version", "sample_id", "task", "source", "media",
        "pipeline", "optional", "identity",
    ]
    if list(metadata) != expected_top or metadata["schema_version"] != "1.2":
        raise ValueError("new samples require canonical Metadata 1.2 ordering")
    if metadata["sample_id"] != sample_id:
        raise ValueError("metadata sample_id differs from directory")
    if metadata["task"] != {
        "id": "Task_534",
        "name": "global_shallow_water_height_anomaly_rollout_forecasting",
        "modality": "v2v",
    }:
        raise ValueError("task identity is not canonical")
    if not FULL_COMMIT.fullmatch(expected_commit):
        raise ValueError("expected commit must be a full lowercase SHA")
    if metadata["pipeline"]["commit"] != expected_commit:
        raise ValueError("pipeline commit differs from expected clean head")
    for role, frames in (("input", 16), ("target", 32)):
        media = metadata["media"][role]
        if list(media) != ["file", "width", "height", "fps", "num_frames"]:
            raise ValueError(f"metadata.media.{role} is not canonical")
        if media != {
            "file": f"{role}_video.mp4", "width": 768, "height": 432,
            "fps": 4.0, "num_frames": frames,
        }:
            raise ValueError(f"metadata.media.{role} differs from task contract")
    fingerprint = metadata["identity"].get("sample_fingerprint")
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def resolve_clean_commit(repository_root: Path) -> str:
    status = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    )
    if status.stdout:
        raise ValueError("formal generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("repository HEAD is not a full lowercase commit SHA")
    return commit
