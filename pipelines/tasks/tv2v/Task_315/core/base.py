"""Metadata 1.2 validation and atomic four-file sample publishing."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
SAMPLE_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
TOP_LEVEL_ORDER = [
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(_canonical_json(logical).encode("utf-8")).hexdigest()


def _exact_object(value: Any, keys: list[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must use exactly this order: {', '.join(keys)}")
    return value


def validate_metadata(
    metadata: dict[str, Any],
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
) -> None:
    if not isinstance(metadata, dict) or list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use the canonical Metadata 1.2 top-level profile")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal generation requires Metadata 1.2")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be non-empty")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")

    task = _exact_object(metadata["task"], ["id", "name", "modality"], "task")
    if task["modality"] != "v2v" or not all(
        isinstance(task[key], str) and task[key] for key in ("id", "name")
    ):
        raise ValueError("metadata.task must contain non-empty id/name and modality=v2v")

    source = _exact_object(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], "source"
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith("s3://"):
        raise ValueError("pipeline source.uri must use s3://")

    media = _exact_object(metadata["media"], ["input", "target"], "media")
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _exact_object(media[role], media_keys, f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        values = (item["width"], item["height"], item["num_frames"])
        if any(not isinstance(value, int) or value <= 0 for value in values):
            raise ValueError(f"metadata.media.{role} integer values must be positive")
        if isinstance(item["fps"], bool) or not isinstance(item["fps"], (int, float)):
            raise TypeError(f"metadata.media.{role}.fps must be numeric")
        if float(item["fps"]) <= 0:
            raise ValueError(f"metadata.media.{role}.fps must be positive")

    pipeline = _exact_object(
        metadata["pipeline"], ["name", "version", "commit"], "pipeline"
    )
    if not all(isinstance(pipeline[key], str) and pipeline[key] for key in ("name", "version")):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    if not isinstance(pipeline["commit"], str) or not FULL_COMMIT.fullmatch(
        pipeline["commit"]
    ):
        raise ValueError("metadata.pipeline.commit must be a full lowercase commit")
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise ValueError("metadata.pipeline.commit does not match expected commit")

    if not isinstance(metadata["optional"], dict):
        raise TypeError("metadata.optional must be an object")
    identity = _exact_object(metadata["identity"], ["sample_fingerprint"], "identity")
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match task/source/optional")


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    dirty = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if dirty:
        raise ValueError("formal Validation/Full generation requires a clean worktree")
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit")
    return commit


def probe_video(path: str | Path) -> dict[str, int | float]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    frame_count = sum(1 for _ in reader)
    width, height = metadata["size"]
    return {
        "width": int(width),
        "height": int(height),
        "fps": float(metadata["fps"]),
        "num_frames": frame_count,
    }


def validate_sample(
    path: str | Path,
    *,
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    root = Path(path)
    if not root.is_dir() or {item.name for item in root.iterdir()} != SAMPLE_FILES:
        raise ValueError(f"sample must contain exactly four canonical files: {root}")
    for name in SAMPLE_FILES:
        if (root / name).stat().st_size <= 0:
            raise ValueError(f"empty sample file: {root / name}")
    prompt = (root / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.endswith("\n") or not prompt.strip():
        raise ValueError("prompt.txt must be non-empty UTF-8 with one trailing newline")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or root.name,
        expected_commit=expected_commit,
    )
    for role in ("input", "target"):
        observed = probe_video(root / f"{role}_video.mp4")
        expected = dict(metadata["media"][role])
        expected.pop("file")
        if observed["width"] != expected["width"] or observed["height"] != expected["height"]:
            raise ValueError(f"{role} dimensions disagree with metadata")
        if observed["num_frames"] != expected["num_frames"]:
            raise ValueError(f"{role} frame count disagrees with metadata")
        if abs(float(observed["fps"]) - float(expected["fps"])) > 1e-6:
            raise ValueError(f"{role} FPS disagrees with metadata")
    if metadata["media"]["input"] != {
        "file": "input_video.mp4",
        **{key: metadata["media"]["target"][key] for key in ("width", "height", "fps", "num_frames")},
    }:
        raise ValueError("Task 315 Input and Target must be exactly frame/geometry aligned")
    return metadata


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    metadata: dict[str, Any]


def write_sample(sample: TaskSample, output_root: str | Path) -> tuple[Path, bool]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / sample.sample_id
    if destination.exists():
        validate_sample(destination, expected_commit=sample.metadata["pipeline"]["commit"])
        return destination, True
    temporary = root / f".{sample.sample_id}.tmp-{os.getpid()}"
    if temporary.exists():
        raise FileExistsError(f"temporary sample collision: {temporary}")
    temporary.mkdir()
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt.rstrip("\n") + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        validate_sample(
            temporary,
            expected_commit=sample.metadata["pipeline"]["commit"],
            expected_sample_id=sample.sample_id,
        )
        os.replace(temporary, destination)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return destination, False
