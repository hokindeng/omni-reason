from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
TOP_LEVEL_ORDER = ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical = {"task": metadata["task"], "source": metadata["source"], "optional": metadata["optional"]}
    return hashlib.sha256(canonical_json(logical).encode("utf-8")).hexdigest()


def validate_metadata(metadata: dict[str, Any], *, sample_id: str, expected_commit: str) -> None:
    if list(metadata) != TOP_LEVEL_ORDER or metadata["schema_version"] != "1.2":
        raise ValueError("Metadata 1.2 canonical top-level fields/order required")
    if metadata["sample_id"] != sample_id or metadata["task"] != {
        "id": "Task_411", "name": "temporal_road_text_spotting_tracking_and_transcription_visualization", "modality": "v2v"
    }:
        raise ValueError("task/sample identity mismatch")
    if metadata["pipeline"]["commit"] != expected_commit or not FULL_COMMIT.fullmatch(expected_commit):
        raise ValueError("pipeline.commit mismatch")
    for role in ("input", "target"):
        media = metadata["media"][role]
        if media["file"] != f"{role}_video.mp4" or media["num_frames"] != 81:
            raise ValueError("media contract mismatch")
        if min(media["width"], media["height"], media["fps"]) <= 0:
            raise ValueError("invalid media properties")
    if metadata["identity"]["sample_fingerprint"] != compute_sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"], check=True, capture_output=True, text=True)
    if status.stdout:
        raise ValueError("formal generation requires a clean worktree")
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("invalid Git commit")
    return commit

