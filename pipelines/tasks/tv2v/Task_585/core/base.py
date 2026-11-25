"""Minimal canonical Metadata 1.2 provenance helpers."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
TOP_LEVEL_ORDER = [
    "schema_version", "sample_id", "task", "source", "media", "pipeline",
    "optional", "identity",
]


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    payload = json.dumps(logical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_metadata(
    metadata: dict[str, Any], *, sample_id: str, expected_commit: str
) -> None:
    if list(metadata) != TOP_LEVEL_ORDER or metadata.get("schema_version") != "1.2":
        raise ValueError("metadata must use the canonical Metadata 1.2 shape")
    if metadata.get("sample_id") != sample_id:
        raise ValueError("metadata sample_id differs from the sample directory")
    if metadata.get("task", {}).get("modality") != "v2v":
        raise ValueError("metadata task modality must equal v2v")
    if metadata.get("pipeline", {}).get("commit") != expected_commit:
        raise ValueError("metadata pipeline commit differs from the expected commit")
    for role in ("input", "target"):
        item = metadata.get("media", {}).get(role, {})
        if item.get("file") != f"{role}_video.mp4":
            raise ValueError(f"metadata media {role} filename is not canonical")
        if min(item.get("width", 0), item.get("height", 0), item.get("num_frames", 0)) <= 0:
            raise ValueError(f"metadata media {role} dimensions are invalid")
        if float(item.get("fps", 0)) <= 0:
            raise ValueError(f"metadata media {role} fps is invalid")
    expected = compute_sample_fingerprint(metadata)
    if metadata.get("identity", {}).get("sample_fingerprint") != expected:
        raise ValueError("metadata sample fingerprint differs")


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    if status:
        raise ValueError("formal Validation/Full requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout.strip()
    if FULL_COMMIT.fullmatch(commit) is None:
        raise ValueError("HEAD is not a full lowercase commit SHA")
    return commit

