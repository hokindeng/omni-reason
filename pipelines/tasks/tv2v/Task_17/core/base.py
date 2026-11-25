"""Task-agnostic writer and validator for the canonical TV2V sample contract."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
METADATA_WRITE_ORDER = (
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
)
TASK_MEMBER_ORDER = ("id", "name", "modality")
SOURCE_MEMBER_ORDER = ("dataset", "split", "sample_id", "uri")
MEDIA_MEMBER_ORDER = ("input", "target")
MEDIA_STREAM_MEMBER_ORDER = ("file", "width", "height", "fps", "num_frames")
PIPELINE_MEMBER_ORDER = ("name", "version", "commit")
IDENTITY_MEMBER_ORDER = ("sample_fingerprint",)
REQUIRED_METADATA_KEYS = set(METADATA_WRITE_ORDER)
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class SampleValidationError(ValueError):
    """Raised when a directory is not a canonical, self-consistent TV2V sample."""


class SampleExistsError(FileExistsError):
    """Raised when a generation run would replace a sample without explicit permission."""


@dataclass(frozen=True)
class TaskSample:
    """Files and metadata that will become one canonical TV2V sample directory."""

    prompt: str
    input_video: Path
    target_video: Path
    metadata: Mapping[str, Any]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_fingerprint(metadata: Mapping[str, Any]) -> str:
    """Compute the Metadata Contract v1.2 logical identity fingerprint."""

    identity_payload = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata.get("optional", {}),
    }
    return hashlib.sha256(canonical_json(identity_payload).encode("utf-8")).hexdigest()


def metadata_json_for_write(metadata: Mapping[str, Any]) -> str:
    """Serialize Metadata 1.2 in the canonical presentation order.

    ``canonical_json`` remains sorted because it defines the order-independent logical identity
    fingerprint. The on-disk record uses the shared/nested order so a reviewer can read shared
    and task-specific fields predictably.
    """

    return json.dumps(_canonical_metadata_for_write(metadata), ensure_ascii=False, indent=2) + "\n"


def _fps_from_fraction(value: str | None) -> float:
    if not value or value == "0/0":
        raise SampleValidationError("ffprobe did not report a usable frame rate")
    numerator, denominator = value.split("/", 1)
    if float(denominator) == 0:
        raise SampleValidationError(f"invalid ffprobe frame rate: {value}")
    return float(numerator) / float(denominator)


def media_info(video_path: Path) -> dict[str, Any]:
    """Return independently measured video properties using ffprobe."""

    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames,nb_frames,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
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
        raise SampleValidationError(f"{video_path} must contain one readable video stream")
    stream = streams[0]
    try:
        frame_count = int(stream.get("nb_read_frames") or stream.get("nb_frames"))
    except (TypeError, ValueError) as exc:
        raise SampleValidationError(f"ffprobe did not report a frame count for {video_path}") from exc
    if frame_count <= 0:
        raise SampleValidationError(f"{video_path} has no decoded video frames")

    duration_value = stream.get("duration") or payload.get("format", {}).get("duration")
    try:
        duration = float(duration_value)
    except (TypeError, ValueError) as exc:
        raise SampleValidationError(f"ffprobe did not report a duration for {video_path}") from exc

    return {
        "file": video_path.name,
        "codec": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _fps_from_fraction(stream.get("avg_frame_rate")),
        "num_frames": frame_count,
        "duration_seconds": duration,
    }


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SampleValidationError(f"metadata.{label} must be an object")
    return value


def _canonical_members(value: Any, expected: tuple[str, ...], label: str) -> dict[str, Any]:
    """Return one mapping in required write order while rejecting missing or extra members."""

    mapping = _require_mapping(value, label)
    actual = set(mapping)
    required = set(expected)
    if actual != required:
        qualified_label = f"metadata.{label}" if label else "metadata"
        raise SampleValidationError(
            f"{qualified_label} must contain exactly {list(expected)}, found {list(mapping)}"
        )
    return {key: mapping[key] for key in expected}


def _canonical_metadata_for_write(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a valid-shape metadata mapping to the workflow-v2 write profile."""

    top_level = _canonical_members(metadata, METADATA_WRITE_ORDER, "")
    media = _canonical_members(top_level["media"], MEDIA_MEMBER_ORDER, "media")
    return {
        "schema_version": top_level["schema_version"],
        "sample_id": top_level["sample_id"],
        "task": _canonical_members(top_level["task"], TASK_MEMBER_ORDER, "task"),
        "source": _canonical_members(top_level["source"], SOURCE_MEMBER_ORDER, "source"),
        "media": {
            "input": _canonical_members(media["input"], MEDIA_STREAM_MEMBER_ORDER, "media.input"),
            "target": _canonical_members(media["target"], MEDIA_STREAM_MEMBER_ORDER, "media.target"),
        },
        "pipeline": _canonical_members(top_level["pipeline"], PIPELINE_MEMBER_ORDER, "pipeline"),
        "optional": _require_mapping(top_level["optional"], "optional"),
        "identity": _canonical_members(top_level["identity"], IDENTITY_MEMBER_ORDER, "identity"),
    }


def _require_member_order(value: Any, expected: tuple[str, ...], label: str) -> Mapping[str, Any]:
    """Reject a metadata record whose serialized member order is not canonical."""

    mapping = _require_mapping(value, label)
    if tuple(mapping) != expected:
        qualified_label = f"metadata.{label}" if label else "metadata"
        raise SampleValidationError(
            f"{qualified_label} member order must be {list(expected)}, found {list(mapping)}"
        )
    return mapping


def validate_metadata_write_profile(metadata: Mapping[str, Any]) -> None:
    """Validate workflow-v2 metadata member order and shared-field placement."""

    _require_member_order(metadata, METADATA_WRITE_ORDER, "")
    _require_member_order(metadata["task"], TASK_MEMBER_ORDER, "task")
    _require_member_order(metadata["source"], SOURCE_MEMBER_ORDER, "source")
    media = _require_member_order(metadata["media"], MEDIA_MEMBER_ORDER, "media")
    _require_member_order(media["input"], MEDIA_STREAM_MEMBER_ORDER, "media.input")
    _require_member_order(media["target"], MEDIA_STREAM_MEMBER_ORDER, "media.target")
    _require_member_order(metadata["pipeline"], PIPELINE_MEMBER_ORDER, "pipeline")
    if not isinstance(metadata["optional"], Mapping):
        raise SampleValidationError("metadata.optional must be an object")
    _require_member_order(metadata["identity"], IDENTITY_MEMBER_ORDER, "identity")


def validate_pipeline_commit(value: object) -> str:
    """Return a formal-generation commit only when it is a full lowercase SHA."""

    if not isinstance(value, str) or not FULL_COMMIT.fullmatch(value):
        raise SampleValidationError("metadata.pipeline.commit must be a full lowercase 40-character SHA")
    return value


def _validate_metadata(
    metadata: Mapping[str, Any],
    sample_directory: Path,
    expected_sample_id: str | None = None,
    expected_pipeline_commit: str | None = None,
) -> None:
    missing = REQUIRED_METADATA_KEYS - set(metadata)
    if missing:
        raise SampleValidationError(f"metadata is missing required keys: {sorted(missing)}")
    validate_metadata_write_profile(metadata)
    if metadata["schema_version"] != "1.2":
        raise SampleValidationError("metadata.schema_version must be '1.2' for formal Task 17 generation")
    sample_id = metadata["sample_id"]
    expected_id = expected_sample_id or sample_directory.name
    if not isinstance(sample_id, str) or sample_id != expected_id:
        raise SampleValidationError("metadata.sample_id must exactly match the sample directory name")

    task = _require_mapping(metadata["task"], "task")
    if not all(isinstance(task.get(key), str) and task[key] for key in ("id", "name", "modality")):
        raise SampleValidationError("metadata.task requires non-empty id, name, and modality strings")
    if task["modality"] != "v2v":
        raise SampleValidationError("metadata.task.modality must be 'v2v'")

    source = _require_mapping(metadata["source"], "source")
    if not all(isinstance(source.get(key), str) and source[key] for key in ("dataset", "split", "sample_id", "uri")):
        raise SampleValidationError("metadata.source requires non-empty dataset, split, sample_id, and uri strings")
    if source["uri"].startswith(("file:", "/")):
        raise SampleValidationError("metadata.source.uri must be a durable source URI, not a local path")

    pipeline = _require_mapping(metadata["pipeline"], "pipeline")
    if not all(isinstance(pipeline.get(key), str) and pipeline[key] for key in ("name", "version")):
        raise SampleValidationError("metadata.pipeline requires non-empty name and version strings")
    commit = validate_pipeline_commit(pipeline.get("commit"))
    if expected_pipeline_commit is not None and commit != validate_pipeline_commit(expected_pipeline_commit):
        raise SampleValidationError("metadata.pipeline.commit does not match the expected producing commit")

    optional = metadata.get("optional", {})
    if not isinstance(optional, Mapping):
        raise SampleValidationError("metadata.optional must be an object when present")
    expected_fingerprint = sample_fingerprint(metadata)
    identity = _require_mapping(metadata["identity"], "identity")
    if identity.get("sample_fingerprint") != expected_fingerprint:
        raise SampleValidationError("metadata.identity.sample_fingerprint does not match task + source + optional")


def _validate_media_declared(metadata: Mapping[str, Any], role: str, measured: Mapping[str, Any]) -> None:
    media = _require_mapping(metadata["media"], "media")
    declared = _require_mapping(media.get(role), f"media.{role}")
    required = ("file", "width", "height", "fps", "num_frames")
    missing = [key for key in required if key not in declared]
    if missing:
        raise SampleValidationError(f"metadata.media.{role} is missing {missing}")
    if declared["file"] != measured["file"]:
        raise SampleValidationError(f"metadata.media.{role}.file does not name the canonical {role} video")
    for key in ("width", "height", "num_frames"):
        if declared[key] != measured[key]:
            raise SampleValidationError(
                f"metadata.media.{role}.{key}={declared[key]!r} does not match video value {measured[key]!r}"
            )
    if abs(float(declared["fps"]) - float(measured["fps"])) > 0.01:
        raise SampleValidationError(
            f"metadata.media.{role}.fps={declared['fps']!r} does not match video value {measured['fps']!r}"
        )
    if "duration_seconds" in declared and abs(float(declared["duration_seconds"]) - float(measured["duration_seconds"])) > 0.08:
        raise SampleValidationError(f"metadata.media.{role}.duration_seconds does not match the encoded video")


def validate_sample(
    sample_directory: Path,
    *,
    expected_sample_id: str | None = None,
    expected_pipeline_commit: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate the strict four-file layout, metadata, and each encoded video."""

    sample_directory = Path(sample_directory)
    if not sample_directory.is_dir():
        raise SampleValidationError(f"sample directory does not exist: {sample_directory}")
    actual_files = {entry.name for entry in sample_directory.iterdir()}
    if actual_files != EXPECTED_FILES:
        raise SampleValidationError(
            f"{sample_directory} must contain exactly {sorted(EXPECTED_FILES)}, found {sorted(actual_files)}"
        )
    for name in EXPECTED_FILES:
        file_path = sample_directory / name
        if not file_path.is_file() or file_path.stat().st_size == 0:
            raise SampleValidationError(f"required sample file is missing or empty: {file_path}")

    prompt = (sample_directory / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise SampleValidationError("prompt.txt must contain a non-empty instruction")
    try:
        metadata = json.loads((sample_directory / "metadata.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SampleValidationError("metadata.json is not valid JSON") from exc
    _validate_metadata(
        metadata,
        sample_directory,
        expected_sample_id=expected_sample_id,
        expected_pipeline_commit=expected_pipeline_commit,
    )

    measured = {
        "input": media_info(sample_directory / "input_video.mp4"),
        "target": media_info(sample_directory / "target_video.mp4"),
    }
    for role, info in measured.items():
        if info["codec"] != "h264" or info["pix_fmt"] != "yuv420p":
            raise SampleValidationError(
                f"{role}_video.mp4 must be H.264/yuv420p, got {info['codec']}/{info['pix_fmt']}"
            )
        _validate_media_declared(metadata, role, info)
    return measured


def archive_existing_sample(sample_directory: Path, archive_root: Path) -> Path:
    """Move an existing sample to a date-partitioned archive instead of deleting it."""

    sample_directory = Path(sample_directory)
    archive_root = Path(archive_root)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive_directory = archive_root / datetime.now(UTC).strftime("%Y-%m")
    archive_directory.mkdir(parents=True, exist_ok=True)
    destination = archive_directory / f"{sample_directory.name}-{stamp}"
    if destination.exists():
        destination = archive_directory / f"{sample_directory.name}-{stamp}-{uuid.uuid4().hex[:8]}"
    shutil.move(str(sample_directory), str(destination))
    return destination


def write_sample(sample: TaskSample, output_directory: Path) -> Path:
    """Atomically publish one already-rendered sample after canonical validation."""

    output_directory = Path(output_directory)
    if output_directory.exists():
        raise SampleExistsError(f"refusing to overwrite existing sample: {output_directory}")
    for source in (sample.input_video, sample.target_video):
        if not Path(source).is_file() or Path(source).stat().st_size == 0:
            raise SampleValidationError(f"rendered source video is absent or empty: {source}")
    if not sample.prompt.strip():
        raise SampleValidationError("sample prompt must not be empty")

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    staging_directory = output_directory.parent / f".{output_directory.name}.staging-{uuid.uuid4().hex}"
    try:
        staging_directory.mkdir()
        shutil.copy2(sample.input_video, staging_directory / "input_video.mp4")
        shutil.copy2(sample.target_video, staging_directory / "target_video.mp4")
        (staging_directory / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
        (staging_directory / "metadata.json").write_text(
            metadata_json_for_write(sample.metadata),
            encoding="utf-8",
        )
        validate_sample(staging_directory, expected_sample_id=output_directory.name)
        os.replace(staging_directory, output_directory)
    except Exception:
        if staging_directory.exists():
            shutil.rmtree(staging_directory)
        raise
    return output_directory


def temporary_directory(prefix: str) -> tempfile.TemporaryDirectory[str]:
    """Expose a named helper so task code never stores temporary media in output directories."""

    return tempfile.TemporaryDirectory(prefix=prefix)


def assert_clean_worktree(repository_root: Path) -> None:
    """Fail closed when a formal Validation or Full run has uncommitted code."""

    result = subprocess.run(
        ["git", "-C", str(repository_root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.stdout:
        raise SampleValidationError("formal Validation/Full generation requires a clean worktree")


def resolve_clean_commit(repository_root: Path) -> str:
    """Return the exact producing commit after enforcing a clean worktree."""

    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return validate_pipeline_commit(result.stdout.strip())
