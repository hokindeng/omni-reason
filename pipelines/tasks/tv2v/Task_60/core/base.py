"""Task-agnostic writer and validator for the TV2V four-file contract."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
CANONICAL_METADATA_KEYS = (
    "schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity",
)
REQUIRED_METADATA_KEYS = set(CANONICAL_METADATA_KEYS)
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class SampleValidationError(ValueError):
    """Raised when a sample is not a self-consistent canonical TV2V package."""


class SampleExistsError(FileExistsError):
    """Raised when generation would replace a sample without explicit permission."""


@dataclass(frozen=True)
class TaskSample:
    prompt: str
    input_video: Path
    target_video: Path
    metadata: Mapping[str, Any]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_fingerprint(metadata: Mapping[str, Any]) -> str:
    """Return Metadata Contract identity over stable source/task facts."""

    payload = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata.get("optional", {}),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _fps(value: str | None) -> float:
    if not value or value == "0/0":
        raise SampleValidationError("ffprobe did not report a usable frame rate")
    numerator, denominator = value.split("/", 1)
    if float(denominator) == 0:
        raise SampleValidationError(f"invalid frame rate: {value}")
    return float(numerator) / float(denominator)


def media_info(video_path: Path) -> dict[str, Any]:
    """Measure one video stream independently with ffprobe."""

    command = [
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames,nb_frames,duration",
        "-show_entries", "format=duration", "-of", "json", str(video_path),
    ]
    try:
        result = subprocess.run(command, check=True, text=True, capture_output=True)
    except FileNotFoundError as exc:
        raise SampleValidationError("ffprobe is required on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise SampleValidationError(f"ffprobe could not decode {video_path}: {exc.stderr.strip()}") from exc
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise SampleValidationError(f"{video_path} must contain exactly one readable video stream")
    stream = streams[0]
    try:
        frames = int(stream.get("nb_read_frames") or stream.get("nb_frames"))
        duration = float(stream.get("duration") or payload.get("format", {}).get("duration"))
    except (TypeError, ValueError) as exc:
        raise SampleValidationError(f"ffprobe returned incomplete media data for {video_path}") from exc
    if frames <= 0 or duration <= 0:
        raise SampleValidationError(f"{video_path} has no decodable frames or duration")
    return {
        "file": video_path.name,
        "codec": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _fps(stream.get("avg_frame_rate")),
        "num_frames": frames,
        "duration_seconds": duration,
    }


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SampleValidationError(f"metadata.{label} must be an object")
    return value


def _require_key_order(value: Mapping[str, Any], expected: tuple[str, ...], label: str) -> None:
    """Enforce workflow v2's human-reviewable JSON presentation profile."""

    actual = tuple(value.keys())
    if actual != expected:
        location = f"metadata.{label}" if label else "metadata"
        raise SampleValidationError(
            f"{location} key order must be {list(expected)}, found {list(actual)}"
        )


def _validate_metadata(
    metadata: Mapping[str, Any],
    sample_directory: Path,
    *,
    expected_sample_id: str | None = None,
    expected_commit: str | None = None,
) -> None:
    missing = REQUIRED_METADATA_KEYS - set(metadata)
    if missing:
        raise SampleValidationError(f"metadata is missing required keys: {sorted(missing)}")
    if metadata["schema_version"] != "1.2":
        raise SampleValidationError("new Task_60 generation requires Metadata 1.2")
    _require_key_order(metadata, CANONICAL_METADATA_KEYS, "")
    if metadata["sample_id"] != (expected_sample_id or sample_directory.name):
        raise SampleValidationError("metadata.sample_id must match its sample directory")
    task = _mapping(metadata["task"], "task")
    _require_key_order(task, ("id", "name", "modality"), "task")
    if not all(isinstance(task.get(key), str) and task[key] for key in ("id", "name", "modality")):
        raise SampleValidationError("metadata.task requires id, name, and modality strings")
    if task["modality"] != "v2v":
        raise SampleValidationError("metadata.task.modality must be 'v2v'")
    source = _mapping(metadata["source"], "source")
    _require_key_order(source, ("dataset", "split", "sample_id", "uri"), "source")
    if not all(isinstance(source.get(key), str) and source[key] for key in ("dataset", "split", "sample_id", "uri")):
        raise SampleValidationError("metadata.source requires dataset, split, sample_id, and uri strings")
    if not source["uri"].startswith("s3://"):
        raise SampleValidationError("pipeline metadata.source.uri must use s3://")
    pipeline = _mapping(metadata["pipeline"], "pipeline")
    _require_key_order(pipeline, ("name", "version", "commit"), "pipeline")
    if not all(
        isinstance(pipeline.get(key), str) and pipeline[key]
        for key in ("name", "version", "commit")
    ):
        raise SampleValidationError("metadata.pipeline requires name, version, and commit strings")
    if not FULL_COMMIT.fullmatch(pipeline["commit"]):
        raise SampleValidationError(
            "metadata.pipeline.commit must be a full lowercase 40-character Git SHA"
        )
    if expected_commit is not None and pipeline["commit"] != expected_commit:
        raise SampleValidationError(
            "metadata.pipeline.commit does not match the expected producing commit"
        )
    optional = metadata.get("optional", {})
    if not isinstance(optional, Mapping):
        raise SampleValidationError("metadata.optional must be an object")
    identity = _mapping(metadata["identity"], "identity")
    _require_key_order(identity, ("sample_fingerprint",), "identity")
    if identity.get("sample_fingerprint") != sample_fingerprint(metadata):
        raise SampleValidationError("metadata identity fingerprint does not match task + source + optional")


def _validate_declared_media(metadata: Mapping[str, Any], role: str, measured: Mapping[str, Any]) -> None:
    media = _mapping(metadata["media"], "media")
    _require_key_order(media, ("input", "target"), "media")
    declared = _mapping(media.get(role), f"media.{role}")
    _require_key_order(declared, ("file", "width", "height", "fps", "num_frames"), f"media.{role}")
    for key in ("file", "width", "height", "fps", "num_frames"):
        if key not in declared:
            raise SampleValidationError(f"metadata.media.{role} is missing {key}")
    if declared["file"] != measured["file"]:
        raise SampleValidationError(f"metadata.media.{role}.file does not match the canonical file")
    for key in ("width", "height", "num_frames"):
        if declared[key] != measured[key]:
            raise SampleValidationError(f"metadata.media.{role}.{key} does not match encoded media")
    if abs(float(declared["fps"]) - float(measured["fps"])) > 0.01:
        raise SampleValidationError(f"metadata.media.{role}.fps does not match encoded media")


def validate_sample(
    sample_directory: Path,
    *,
    expected_sample_id: str | None = None,
    expected_commit: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate strict layout, metadata, and independent H.264/yuv420p media facts."""

    sample_directory = Path(sample_directory)
    if not sample_directory.is_dir():
        raise SampleValidationError(f"sample directory does not exist: {sample_directory}")
    actual = {entry.name for entry in sample_directory.iterdir()}
    if actual != EXPECTED_FILES:
        raise SampleValidationError(f"sample must contain exactly {sorted(EXPECTED_FILES)}, found {sorted(actual)}")
    if any(not (sample_directory / name).is_file() or (sample_directory / name).stat().st_size == 0 for name in EXPECTED_FILES):
        raise SampleValidationError("a required sample file is absent or empty")
    if not (sample_directory / "prompt.txt").read_text(encoding="utf-8").strip():
        raise SampleValidationError("prompt.txt must be non-empty")
    try:
        metadata = json.loads((sample_directory / "metadata.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SampleValidationError("metadata.json is not valid JSON") from exc
    _validate_metadata(
        metadata,
        sample_directory,
        expected_sample_id=expected_sample_id,
        expected_commit=expected_commit,
    )
    measured = {
        "input": media_info(sample_directory / "input_video.mp4"),
        "target": media_info(sample_directory / "target_video.mp4"),
    }
    for role, info in measured.items():
        if info["codec"] != "h264" or info["pix_fmt"] != "yuv420p":
            raise SampleValidationError(f"{role}_video.mp4 must be H.264/yuv420p, got {info['codec']}/{info['pix_fmt']}")
        _validate_declared_media(metadata, role, info)
    return measured


def archive_existing_sample(sample_directory: Path, archive_root: Path) -> Path:
    """Preserve an invalid/replaced sample in a date-partitioned archive."""

    now = datetime.now(timezone.utc)
    archive_directory = Path(archive_root) / now.strftime("%Y-%m")
    archive_directory.mkdir(parents=True, exist_ok=True)
    destination = archive_directory / f"{Path(sample_directory).name}-{now.strftime('%Y%m%dT%H%M%SZ')}"
    if destination.exists():
        destination = archive_directory / f"{destination.name}-{uuid.uuid4().hex[:8]}"
    shutil.move(str(sample_directory), str(destination))
    return destination


def write_sample(sample: TaskSample, output_directory: Path) -> Path:
    """Atomically create one canonical package without replacing an existing sample."""

    output_directory = Path(output_directory)
    if output_directory.exists():
        raise SampleExistsError(f"refusing to overwrite existing sample: {output_directory}")
    if not sample.prompt.strip():
        raise SampleValidationError("sample prompt must not be empty")
    for video in (sample.input_video, sample.target_video):
        if not Path(video).is_file() or Path(video).stat().st_size == 0:
            raise SampleValidationError(f"rendered source video is absent or empty: {video}")
    output_directory.parent.mkdir(parents=True, exist_ok=True)
    staging = output_directory.parent / f".{output_directory.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir()
    shutil.copy2(sample.input_video, staging / "input_video.mp4")
    shutil.copy2(sample.target_video, staging / "target_video.mp4")
    (staging / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
    (staging / "metadata.json").write_text(json.dumps(dict(sample.metadata), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pipeline = _mapping(sample.metadata.get("pipeline"), "pipeline")
    validate_sample(
        staging,
        expected_sample_id=output_directory.name,
        expected_commit=pipeline.get("commit"),
    )
    os.replace(staging, output_directory)
    return output_directory


def assert_clean_worktree(repository_root: Path) -> None:
    """Fail closed before formal Validation or Full generation."""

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
        encoding="utf-8",
    )
    if result.stdout:
        raise SampleValidationError(
            "formal Validation/Full generation requires a clean worktree"
        )


def resolve_clean_commit(repository_root: Path) -> str:
    """Return the exact clean commit that must be written to Metadata 1.2."""

    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise SampleValidationError("git HEAD is not a full lowercase commit SHA")
    return commit
