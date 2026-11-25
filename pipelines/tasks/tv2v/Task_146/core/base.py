"""Metadata Contract v1.2 and atomic four-file publishing."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
TOP_LEVEL_ORDER = [
    "schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"
]
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    metadata: dict[str, Any]


def canonical_fingerprint(metadata: dict[str, Any]) -> str:
    payload = json.dumps(
        {key: metadata[key] for key in ("task", "source", "optional")},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    result = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(result.values()) <= 0:
        raise ValueError(f"invalid video metadata: {path}: {result}")
    return result


def validate_sample(directory: Path, expected_commit: str | None = None) -> None:
    files = {item.name for item in directory.iterdir() if not item.name.startswith(".")}
    if files != EXPECTED_FILES:
        raise ValueError(f"invalid four-file sample: {directory}: {sorted(files)}")
    if any((directory / name).stat().st_size == 0 for name in EXPECTED_FILES):
        raise ValueError(f"empty sample file: {directory}")
    prompt = (directory / "prompt.txt").read_text()
    if prompt != prompt.strip() + "\n":
        raise ValueError("prompt must have one normalized trailing newline")
    metadata = json.loads((directory / "metadata.json").read_text())
    if list(metadata) != TOP_LEVEL_ORDER or metadata["schema_version"] != "1.2":
        raise ValueError("invalid Metadata Contract version or ordering")
    if metadata["sample_id"] != directory.name:
        raise ValueError("sample identity mismatch")
    task = metadata["task"]
    if not re.fullmatch(
        rf"{re.escape(task['id'])}_{re.escape(task['name'])}_\d{{9}}", directory.name
    ):
        raise ValueError("non-canonical sample ID")
    if metadata["source"]["uri"].startswith("s3://") is False:
        raise ValueError("source URI must use canonical Raw S3")
    if metadata["identity"]["sample_fingerprint"] != canonical_fingerprint(metadata):
        raise ValueError("fingerprint mismatch")
    pipeline = metadata.get("pipeline")
    if list(pipeline or {}) != ["name", "version", "commit"]:
        raise ValueError("Metadata 1.2 pipeline provenance is incomplete or unordered")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError("pipeline.commit must be a full lowercase 40-character SHA")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("pipeline.commit does not match the expected generation commit")
    for role in ("input", "target"):
        observed = video_metadata(directory / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(observed[key]) != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")


def write_sample(sample: TaskSample, output_root: Path) -> tuple[Path, bool]:
    destination = output_root / sample.sample_id
    expected_commit = sample.metadata["pipeline"]["commit"]
    if destination.exists():
        validate_sample(destination, expected_commit)
        return destination, True
    output_root.mkdir(parents=True, exist_ok=True)
    parent = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}-", dir=output_root))
    temporary = parent / sample.sample_id
    temporary.mkdir()
    try:
        shutil.copy2(sample.input_video, temporary / "input_video.mp4")
        shutil.copy2(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt.strip() + "\n")
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n"
        )
        validate_sample(temporary, expected_commit)
        temporary.rename(destination)
        parent.rmdir()
    except Exception:
        shutil.rmtree(parent, ignore_errors=True)
        raise
    return destination, False


def resolve_clean_commit(repository_root: Path) -> str:
    status = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    )
    if status.stdout:
        raise ValueError("formal Validation/Full Generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit
