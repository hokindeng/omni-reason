"""Task-agnostic writer and validator for the canonical TV2V sample contract."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
REQUIRED_METADATA_KEYS = {"schema_version", "sample_id", "task", "source", "media", "pipeline", "identity"}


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
    """Serialize a stable JSON value for logical sample identity."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_fingerprint(metadata: Mapping[str, Any]) -> str:
    """Compute the Metadata Contract v1.1 logical identity fingerprint."""

    payload = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata.get("optional", {}),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _fps_from_fraction(value: str | None) -> float:
    if not value or value == "0/0" or "/" not in value:
        raise SampleValidationError("ffprobe did not report a usable frame rate")
    numerator, denominator = value.split("/", 1)
    if float(denominator) == 0:
        raise SampleValidationError(f"invalid ffprobe frame rate: {value}")
    return float(numerator) / float(denominator)


def media_info(video_path: Path) -> dict[str, Any]:
    """Return independently measured properties for one encoded video."""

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
        raise SampleValidationError(f"{video_path} must have exactly one readable video stream")
    stream = streams[0]
    try:
        frame_count = int(stream.get("nb_read_frames") or stream.get("nb_frames"))
        duration = float(stream.get("duration") or payload.get("format", {}).get("duration"))
        width = int(stream["width"])
        height = int(stream["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SampleValidationError(f"ffprobe did not report complete media information for {video_path}") from exc
    if frame_count <= 0 or duration <= 0:
        raise SampleValidationError(f"{video_path} has no decoded frames or duration")
    return {
        "file": video_path.name,
        "codec": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": width,
        "height": height,
        "fps": _fps_from_fraction(stream.get("avg_frame_rate")),
        "num_frames": frame_count,
        "duration_seconds": duration,
    }


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SampleValidationError(f"metadata.{label} must be an object")
    return value


def _nonempty_fields(mapping: Mapping[str, Any], label: str, fields: tuple[str, ...]) -> None:
    missing = [field for field in fields if not isinstance(mapping.get(field), str) or not mapping[field]]
    if missing:
        raise SampleValidationError(f"metadata.{label} requires non-empty {', '.join(missing)}")


def _validate_metadata(metadata: Mapping[str, Any], directory: Path, expected_sample_id: str | None) -> None:
    missing = REQUIRED_METADATA_KEYS - set(metadata)
    if missing:
        raise SampleValidationError(f"metadata is missing required keys: {sorted(missing)}")
    if metadata["schema_version"] != "1.1":
        raise SampleValidationError("metadata.schema_version must be '1.1'")
    sample_id = metadata["sample_id"]
    if not isinstance(sample_id, str) or sample_id != (expected_sample_id or directory.name):
        raise SampleValidationError("metadata.sample_id must exactly match the sample directory name")
    task = _mapping(metadata["task"], "task")
    _nonempty_fields(task, "task", ("id", "name", "modality"))
    if task["modality"] != "v2v":
        raise SampleValidationError("metadata.task.modality must be 'v2v'")
    source = _mapping(metadata["source"], "source")
    _nonempty_fields(source, "source", ("dataset", "split", "sample_id", "uri"))
    if source["uri"].startswith(("file:", "/")):
        raise SampleValidationError("metadata.source.uri must be a durable non-local source URI")
    pipeline = _mapping(metadata["pipeline"], "pipeline")
    _nonempty_fields(pipeline, "pipeline", ("name", "version"))
    if not isinstance(metadata.get("optional", {}), Mapping):
        raise SampleValidationError("metadata.optional must be an object when present")
    identity = _mapping(metadata["identity"], "identity")
    if identity.get("sample_fingerprint") != sample_fingerprint(metadata):
        raise SampleValidationError("metadata.identity.sample_fingerprint does not match task + source + optional")


def _validate_declared_media(metadata: Mapping[str, Any], role: str, measured: Mapping[str, Any]) -> None:
    media = _mapping(metadata["media"], "media")
    declared = _mapping(media.get(role), f"media.{role}")
    required = ("file", "width", "height", "fps", "num_frames")
    missing = [key for key in required if key not in declared]
    if missing:
        raise SampleValidationError(f"metadata.media.{role} is missing {missing}")
    if declared["file"] != measured["file"]:
        raise SampleValidationError(f"metadata.media.{role}.file does not name the canonical video")
    for key in ("width", "height", "num_frames"):
        if declared[key] != measured[key]:
            raise SampleValidationError(f"metadata.media.{role}.{key} does not match encoded media")
    if abs(float(declared["fps"]) - float(measured["fps"])) > 0.01:
        raise SampleValidationError(f"metadata.media.{role}.fps does not match encoded media")
    if "duration_seconds" in declared and abs(float(declared["duration_seconds"]) - float(measured["duration_seconds"])) > 0.08:
        raise SampleValidationError(f"metadata.media.{role}.duration_seconds does not match encoded media")


def validate_sample(sample_directory: Path, *, expected_sample_id: str | None = None) -> dict[str, dict[str, Any]]:
    """Validate strict layout, Metadata Contract v1.1, and each H.264 video."""

    directory = Path(sample_directory)
    if not directory.is_dir():
        raise SampleValidationError(f"sample directory does not exist: {directory}")
    actual = {entry.name for entry in directory.iterdir()}
    if actual != EXPECTED_FILES:
        raise SampleValidationError(f"{directory} must contain exactly {sorted(EXPECTED_FILES)}, found {sorted(actual)}")
    for name in EXPECTED_FILES:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise SampleValidationError(f"required sample file is missing or empty: {path}")
    if not (directory / "prompt.txt").read_text(encoding="utf-8").strip():
        raise SampleValidationError("prompt.txt must contain a non-empty instruction")
    try:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SampleValidationError("metadata.json is not valid JSON") from exc
    _validate_metadata(metadata, directory, expected_sample_id)
    measured = {
        "input": media_info(directory / "input_video.mp4"),
        "target": media_info(directory / "target_video.mp4"),
    }
    for role, info in measured.items():
        if info["codec"] != "h264" or info["pix_fmt"] != "yuv420p":
            raise SampleValidationError(f"{role}_video.mp4 must be H.264/yuv420p, got {info['codec']}/{info['pix_fmt']}")
        _validate_declared_media(metadata, role, info)
    return measured


def archive_existing_sample(sample_directory: Path, archive_root: Path) -> Path:
    """Move a sample into a dated archive rather than deleting it."""

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive_directory = Path(archive_root) / datetime.now(UTC).strftime("%Y-%m")
    archive_directory.mkdir(parents=True, exist_ok=True)
    destination = archive_directory / f"{Path(sample_directory).name}-{stamp}"
    if destination.exists():
        destination = archive_directory / f"{Path(sample_directory).name}-{stamp}-{uuid.uuid4().hex[:8]}"
    shutil.move(str(sample_directory), str(destination))
    return destination


def write_sample(sample: TaskSample, output_directory: Path) -> Path:
    """Atomically publish one already-rendered sample after full validation."""

    output = Path(output_directory)
    if output.exists():
        raise SampleExistsError(f"refusing to overwrite existing sample: {output}")
    if not sample.prompt.strip():
        raise SampleValidationError("sample prompt must not be empty")
    for source in (sample.input_video, sample.target_video):
        if not Path(source).is_file() or Path(source).stat().st_size == 0:
            raise SampleValidationError(f"rendered source video is absent or empty: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.staging-{uuid.uuid4().hex}"
    try:
        staging.mkdir()
        shutil.copy2(sample.input_video, staging / "input_video.mp4")
        shutil.copy2(sample.target_video, staging / "target_video.mp4")
        (staging / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
        (staging / "metadata.json").write_text(
            json.dumps(dict(sample.metadata), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(staging, expected_sample_id=output.name)
        os.replace(staging, output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return output


def temporary_directory(prefix: str) -> tempfile.TemporaryDirectory[str]:
    """Create temporary media outside the output tree."""

    return tempfile.TemporaryDirectory(prefix=prefix)
