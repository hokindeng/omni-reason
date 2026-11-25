from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical = {key: metadata[key] for key in ("task", "source", "optional")}
    return hashlib.sha256(canonical_json(logical).encode()).hexdigest()


def clean_commit(repository_root: Path) -> str:
    status = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True, capture_output=True, text=True,
    ).stdout
    if status:
        raise ValueError("formal generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("invalid generation commit")
    return commit


def validate_metadata(metadata: dict[str, Any], sample_id: str, commit: str) -> None:
    expected = ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"]
    if list(metadata) != expected or metadata["schema_version"] != "1.2":
        raise ValueError("metadata must use canonical Metadata 1.2 structure")
    if metadata["sample_id"] != sample_id or metadata["pipeline"]["commit"] != commit:
        raise ValueError("metadata identity or generation commit mismatch")
    if metadata["task"] != {
        "id": "Task_744", "name": "echocardiography_sparse_expert_wall_annotation_visualization", "modality": "v2v"
    }:
        raise ValueError("metadata task mismatch")
    for role in ("input", "target"):
        media = metadata["media"][role]
        if media["file"] != f"{role}_video.mp4" or min(media["width"], media["height"], media["fps"], media["num_frames"]) <= 0:
            raise ValueError(f"invalid {role} media metadata")
    if metadata["identity"] != {"sample_fingerprint": sample_fingerprint(metadata)}:
        raise ValueError("sample fingerprint mismatch")
