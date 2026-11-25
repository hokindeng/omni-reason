"""Minimal canonical Metadata 1.2 helpers for Task 743."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

ORDER = ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(metadata):
    value = {"task": metadata["task"], "source": metadata["source"], "optional": metadata["optional"]}
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def clean_commit(repository):
    status = subprocess.check_output(
        ["git", "-C", str(repository), "status", "--porcelain=v1", "--untracked-files=all"], text=True
    )
    if status:
        raise ValueError("formal generation requires a clean worktree")
    commit = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("invalid producing commit")
    return commit


def validate_metadata(value, sample_id, commit):
    if list(value) != ORDER or value["schema_version"] != "1.2":
        raise ValueError("metadata top-level profile is not canonical Metadata 1.2")
    if value["sample_id"] != sample_id or value["task"] != {
        "id": "Task_743", "name": "basketball_pose_track_visualization", "modality": "v2v"
    }:
        raise ValueError("metadata task/sample identity mismatch")
    if value["pipeline"]["commit"] != commit or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("metadata producing commit mismatch")
    if value["identity"] != {"sample_fingerprint": fingerprint(value)}:
        raise ValueError("metadata fingerprint mismatch")
    for role in ("input", "target"):
        media = value["media"][role]
        if media["file"] != f"{role}_video.mp4" or min(media["width"], media["height"], media["fps"], media["num_frames"]) <= 0:
            raise ValueError("invalid media metadata")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
