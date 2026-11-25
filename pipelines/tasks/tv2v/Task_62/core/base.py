"""Task-agnostic writer and validator for Metadata Contract v1.2 samples."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
TOP_LEVEL_KEYS = (
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
)
MEDIA_KEYS = ("file", "width", "height", "fps", "num_frames")
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class SampleValidationError(ValueError):
    """Raised when a sample violates the canonical four-file contract."""


class SampleExistsError(FileExistsError):
    """Raised when publishing would overwrite an existing sample."""


@dataclass(frozen=True)
class TaskSample:
    prompt: str
    input_video: Path
    target_video: Path
    metadata: Mapping[str, Any]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_fingerprint(metadata: Mapping[str, Any]) -> str:
    payload = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def resolve_clean_commit(repository_root: Path) -> str:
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
            "formal Validation/Full Generation requires a clean worktree"
        )
    commit = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise SampleValidationError("git HEAD is not a full lowercase commit SHA")
    return commit


def _fps(value: str) -> float:
    numerator, denominator = value.split("/", 1)
    if float(denominator) == 0:
        raise SampleValidationError(f"invalid frame rate: {value}")
    return float(numerator) / float(denominator)


def media_info(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise SampleValidationError("ffprobe is required on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise SampleValidationError(f"ffprobe failed for {path}: {exc.stderr.strip()}") from exc
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise SampleValidationError(f"{path} must contain exactly one readable video stream")
    stream = streams[0]
    try:
        return {
            "file": path.name,
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "fps": _fps(stream["avg_frame_rate"]),
            "num_frames": int(stream.get("nb_read_frames") or stream["nb_frames"]),
            "_codec": stream["codec_name"],
            "_pix_fmt": stream["pix_fmt"],
        }
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise SampleValidationError(f"ffprobe returned incomplete media data for {path}") from exc


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SampleValidationError(f"metadata.{label} must be an object")
    return value


def _require_strings(value: Mapping[str, Any], label: str, keys: tuple[str, ...]) -> None:
    missing = [key for key in keys if not isinstance(value.get(key), str) or not value[key]]
    if missing:
        raise SampleValidationError(f"metadata.{label} requires non-empty {missing}")


def validate_metadata(
    metadata: Mapping[str, Any], sample_id: str, measured: Mapping[str, Mapping[str, Any]]
) -> None:
    if tuple(metadata) != TOP_LEVEL_KEYS:
        raise SampleValidationError(f"metadata keys must use canonical order {TOP_LEVEL_KEYS}")
    if metadata["schema_version"] != "1.2" or metadata["sample_id"] != sample_id:
        raise SampleValidationError("schema_version or sample_id is invalid")
    task = _object(metadata["task"], "task")
    if tuple(task) != ("id", "name", "modality"):
        raise SampleValidationError("metadata.task fields/order are invalid")
    _require_strings(task, "task", ("id", "name", "modality"))
    if task["modality"] != "v2v":
        raise SampleValidationError("metadata.task.modality must be v2v")
    source = _object(metadata["source"], "source")
    if tuple(source) != ("dataset", "split", "sample_id", "uri"):
        raise SampleValidationError("metadata.source fields/order are invalid")
    _require_strings(source, "source", ("dataset", "split", "sample_id", "uri"))
    if source["uri"].startswith(("file:", "/", "\\")) or ":\\" in source["uri"]:
        raise SampleValidationError("metadata.source.uri must be durable and non-local")
    pipeline = _object(metadata["pipeline"], "pipeline")
    if tuple(pipeline) != ("name", "version", "commit"):
        raise SampleValidationError("metadata.pipeline fields/order are invalid")
    _require_strings(pipeline, "pipeline", ("name", "version", "commit"))
    if not FULL_COMMIT.fullmatch(pipeline["commit"]):
        raise SampleValidationError(
            "metadata.pipeline.commit must be a full lowercase 40-character SHA"
        )
    optional = _object(metadata["optional"], "optional")
    identity = _object(metadata["identity"], "identity")
    if tuple(identity) != ("sample_fingerprint",):
        raise SampleValidationError("metadata.identity fields/order are invalid")
    if identity["sample_fingerprint"] != sample_fingerprint(metadata):
        raise SampleValidationError("sample_fingerprint does not match task + source + optional")
    media = _object(metadata["media"], "media")
    if tuple(media) != ("input", "target"):
        raise SampleValidationError("metadata.media fields/order are invalid")
    for role in ("input", "target"):
        declared = _object(media[role], f"media.{role}")
        if tuple(declared) != MEDIA_KEYS:
            raise SampleValidationError(f"metadata.media.{role} fields/order are invalid")
        actual = measured[role]
        if declared["file"] != f"{role}_video.mp4":
            raise SampleValidationError(f"metadata.media.{role}.file is not canonical")
        for key in ("width", "height", "num_frames"):
            if declared[key] != actual[key]:
                raise SampleValidationError(f"metadata.media.{role}.{key} disagrees with media")
        if abs(float(declared["fps"]) - float(actual["fps"])) > 0.01:
            raise SampleValidationError(f"metadata.media.{role}.fps disagrees with media")
    if not isinstance(optional, Mapping):
        raise SampleValidationError("metadata.optional must be an object")


def validate_sample(directory: Path, *, expected_sample_id: str | None = None) -> dict[str, Any]:
    directory = Path(directory)
    if not directory.is_dir() or {item.name for item in directory.iterdir()} != EXPECTED_FILES:
        raise SampleValidationError(f"{directory} must contain exactly four canonical files")
    for name in EXPECTED_FILES:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise SampleValidationError(f"missing or empty canonical file: {path}")
    if not (directory / "prompt.txt").read_text(encoding="utf-8").strip():
        raise SampleValidationError("prompt.txt is empty")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    measured = {
        "input": media_info(directory / "input_video.mp4"),
        "target": media_info(directory / "target_video.mp4"),
    }
    for role, info in measured.items():
        if info["_codec"] != "h264" or info["_pix_fmt"] != "yuv420p":
            raise SampleValidationError(f"{role} video must be H.264/yuv420p")
    validate_metadata(metadata, expected_sample_id or directory.name, measured)
    return measured


def write_sample(sample: TaskSample, output_directory: Path) -> Path:
    output = Path(output_directory)
    if output.exists():
        raise SampleExistsError(f"refusing to overwrite existing sample: {output}")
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
