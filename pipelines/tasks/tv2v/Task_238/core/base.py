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
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")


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
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _require_keys(value: Any, keys: list[str], *, field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must use exactly this order: {', '.join(keys)}")
    return value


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
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if prompt != prompt.strip() + "\n":
        raise ValueError("prompt must have one normalized trailing newline")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if list(metadata) != TOP_LEVEL_ORDER or metadata["schema_version"] != "1.2":
        raise ValueError("invalid Metadata Contract version or ordering")
    if metadata["sample_id"] != directory.name:
        raise ValueError("sample identity mismatch")
    task = _require_keys(metadata["task"], ["id", "name", "modality"], field="task")
    if task["modality"] != "v2v" or not all(
        isinstance(task[key], str) and task[key] for key in ("id", "name")
    ):
        raise ValueError("invalid task identity or modality")
    if not re.fullmatch(
        rf"{re.escape(task['id'])}_{re.escape(task['name'])}_\d{{9}}", directory.name
    ):
        raise ValueError("non-canonical sample ID")
    source = _require_keys(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], field="source"
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("source fields must be non-empty strings")
    if not source["uri"].startswith("s3://"):
        raise ValueError("source URI must use canonical Raw S3")
    media = _require_keys(metadata["media"], ["input", "target"], field="media")
    for role in ("input", "target"):
        declared = _require_keys(
            media[role],
            ["file", "width", "height", "fps", "num_frames"],
            field=f"media.{role}",
        )
        if declared["file"] != f"{role}_video.mp4":
            raise ValueError(f"non-canonical {role} media filename")
        if (
            not isinstance(declared["width"], int)
            or not isinstance(declared["height"], int)
            or not isinstance(declared["num_frames"], int)
            or isinstance(declared["fps"], bool)
            or not isinstance(declared["fps"], (int, float))
            or min(
                declared["width"],
                declared["height"],
                declared["num_frames"],
                float(declared["fps"]),
            )
            <= 0
        ):
            raise ValueError(f"invalid {role} media declaration")
    identity = _require_keys(metadata["identity"], ["sample_fingerprint"], field="identity")
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != canonical_fingerprint(metadata):
        raise ValueError("fingerprint mismatch")
    pipeline = _require_keys(
        metadata["pipeline"], ["name", "version", "commit"], field="pipeline"
    )
    if not all(isinstance(pipeline[key], str) and pipeline[key] for key in ("name", "version")):
        raise ValueError("pipeline name and version must be non-empty strings")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError("pipeline.commit must be a full lowercase 40-character SHA")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("pipeline.commit does not match the expected generation commit")
    if not isinstance(metadata.get("optional"), dict):
        raise ValueError("metadata.optional must be an object")
    for role in ("input", "target"):
        observed = video_metadata(directory / f"{role}_video.mp4")
        declared = media[role]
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
        (temporary / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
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
        encoding="utf-8",
    )
    if status.stdout:
        raise ValueError("formal Validation/Full Generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase 40-character SHA")
    return commit
