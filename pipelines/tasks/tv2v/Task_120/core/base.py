"""Metadata Contract v1.2 and safe local four-file sample writer."""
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
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    metadata: dict[str, Any]


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata.get("optional", {}),
    }
    payload = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    result = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(result["width"], result["height"], result["num_frames"]) <= 0:
        raise ValueError(f"Invalid video stream: {path}")
    return result


def validate_metadata(
    metadata: dict[str, Any], sample_id: str, expected_commit: str | None = None
) -> None:
    if list(metadata) != [
        "schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"
    ]:
        raise ValueError("metadata must use the canonical Metadata 1.2 key order")
    if metadata["schema_version"] != "1.2" or metadata["sample_id"] != sample_id:
        raise ValueError("metadata schema_version/sample_id mismatch")
    task = metadata["task"]
    if list(task) != ["id", "name", "modality"] or not task["id"] or not task["name"]:
        raise ValueError("invalid canonical task metadata")
    if task["modality"] != "v2v":
        raise ValueError("task modality must be v2v")
    if not re.fullmatch(rf"{re.escape(task['id'])}_{re.escape(task['name'])}_\d{{9}}", sample_id):
        raise ValueError("sample_id does not match task identity")
    source = metadata["source"]
    if list(source) != ["dataset", "split", "sample_id", "uri"] or not all(source.values()):
        raise ValueError("invalid canonical source metadata")
    if list(metadata["media"]) != ["input", "target"]:
        raise ValueError("media must contain input then target")
    for role in ("input", "target"):
        media = metadata["media"][role]
        if list(media) != ["file", "width", "height", "fps", "num_frames"]:
            raise ValueError(f"invalid canonical {role} media order")
        if media["file"] != f"{role}_video.mp4" or min(
            media["width"], media["height"], media["fps"], media["num_frames"]
        ) <= 0:
            raise ValueError(f"invalid {role} media")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("optional must be an object")
    pipeline = metadata["pipeline"]
    if list(pipeline) != ["name", "version", "commit"]:
        raise ValueError("invalid canonical pipeline metadata")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError("pipeline.commit must be a full lowercase 40-character SHA")
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("pipeline.commit does not match expected generation commit")
    fingerprint = metadata["identity"].get("sample_fingerprint", "")
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("invalid sample fingerprint")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample fingerprint mismatch")


def validate_sample(destination: Path, expected_commit: str | None = None) -> None:
    destination = Path(destination)
    files = {path.name for path in destination.iterdir() if not path.name.startswith(".")}
    if files != EXPECTED_FILES or any((destination / name).stat().st_size <= 0 for name in files):
        raise ValueError(f"invalid four-file sample: {destination}")
    if not (destination / "prompt.txt").read_text(encoding="utf-8").strip():
        raise ValueError("empty prompt")
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, destination.name, expected_commit)
    for role in ("input", "target"):
        observed = video_metadata(destination / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if observed[key] != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(observed["fps"] - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")


def write_sample(sample: TaskSample, output_root: Path) -> Path:
    output_root = Path(output_root)
    destination = output_root / sample.sample_id
    expected_commit = sample.metadata["pipeline"]["commit"]
    if destination.exists():
        validate_sample(destination, expected_commit)
        return destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}-", dir=output_root))
    temporary = temporary_parent / sample.sample_id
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
        temporary_parent.rmdir()
    except Exception:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise
    return destination


def resolve_clean_commit(repository_root: Path) -> str:
    status = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True, capture_output=True, text=True,
    )
    if status.stdout:
        raise ValueError("formal Validation/Full Generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase 40-character SHA")
    return commit
