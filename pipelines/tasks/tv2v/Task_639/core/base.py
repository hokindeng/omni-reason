"""Metadata 1.2 and exact four-file helpers for Task 639."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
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


def assert_clean_worktree(repository_root: str | Path) -> None:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(repository_root),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stdout:
        raise ValueError("formal generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def _require_keys(value: Any, keys: list[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError(f"metadata.{field} must use canonical fields/order: {keys}")
    return value


def validate_metadata(
    metadata: dict[str, Any], *, sample_id: str, expected_commit: str
) -> None:
    if list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level fields/order")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal generation requires Metadata 1.2")
    if metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")
    task = _require_keys(metadata["task"], ["id", "name", "modality"], "task")
    if task != {
        "id": "Task_639",
        "name": "first_frame_query_point_trajectory_visualization",
        "modality": "v2v",
    }:
        raise ValueError("metadata.task does not identify Task 639")
    source = _require_keys(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], "source"
    )
    if not all(isinstance(item, str) and item for item in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith("s3://"):
        raise ValueError("metadata.source.uri must identify immutable Raw S3")
    media = _require_keys(metadata["media"], ["input", "target"], "media")
    for role in ("input", "target"):
        item = _require_keys(
            media[role],
            ["file", "width", "height", "fps", "num_frames"],
            f"media.{role}",
        )
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        if min(item["width"], item["height"], item["fps"], item["num_frames"]) <= 0:
            raise ValueError(f"metadata.media.{role} values must be positive")
    pipeline = _require_keys(
        metadata["pipeline"], ["name", "version", "commit"], "pipeline"
    )
    if pipeline["commit"] != expected_commit or not FULL_COMMIT.fullmatch(
        expected_commit
    ):
        raise ValueError("metadata.pipeline.commit is not the exact producing commit")
    if not isinstance(metadata["optional"], dict):
        raise TypeError("metadata.optional must be an object")
    identity = _require_keys(metadata["identity"], ["sample_fingerprint"], "identity")
    observed = identity["sample_fingerprint"]
    if not isinstance(observed, str) or not FINGERPRINT.fullmatch(observed):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if observed != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match task/source/optional")


def probe_video(path: Path) -> dict[str, int | float]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    reader.close()
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    width, height = metadata["size"]
    fps = float(metadata["fps"])
    if frames <= 0 or seconds <= 0:
        raise ValueError(f"video is empty: {path}")
    return {
        "width": int(width),
        "height": int(height),
        "fps": fps,
        "num_frames": int(frames),
    }


def validate_sample(sample_dir: str | Path, *, expected_commit: str) -> dict[str, Any]:
    root = Path(sample_dir)
    if {item.name for item in root.iterdir()} != FILES:
        raise ValueError(f"sample must contain exactly {sorted(FILES)}")
    if any(
        (not (root / item).is_file()) or (root / item).stat().st_size == 0
        for item in FILES
    ):
        raise ValueError("all four canonical files must be non-empty regular files")
    prompt = (root / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("prompt.txt must be non-empty UTF-8")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=root.name, expected_commit=expected_commit)
    probes = {
        role: probe_video(root / f"{role}_video.mp4") for role in ("input", "target")
    }
    for role, probe in probes.items():
        declared = metadata["media"][role]
        if probe["width"] != declared["width"] or probe["height"] != declared["height"]:
            raise ValueError(f"{role} dimensions disagree with metadata")
        if probe["num_frames"] != declared["num_frames"]:
            raise ValueError(f"{role} frame count disagrees with metadata")
        if abs(float(probe["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} FPS disagrees with metadata")
    if probes["input"] != probes["target"]:
        raise ValueError(
            "Task 639 requires frame/time/geometry aligned Input and Target"
        )
    return {"sample_id": root.name, "media": probes, "valid": True}


def publish_sample(
    staging_dir: str | Path, output_dir: str | Path, *, expected_commit: str
) -> str:
    staging = Path(staging_dir)
    destination = Path(output_dir)
    validate_sample(staging, expected_commit=expected_commit)
    if destination.exists():
        validate_sample(destination, expected_commit=expected_commit)
        return "skipped"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".publishing")
    if temporary.exists():
        shutil.rmtree(temporary)
    shutil.copytree(staging, temporary)
    try:
        temporary.rename(destination)
    except FileExistsError:
        shutil.rmtree(temporary)
        validate_sample(destination, expected_commit=expected_commit)
        return "skipped"
    return "created"
