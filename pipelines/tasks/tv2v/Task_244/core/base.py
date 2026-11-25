"""Task-agnostic writer and Metadata 1.2 validator for TV2V samples."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg

EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
METADATA_SCHEMA_CURRENT = "1.2"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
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


class SampleValidationError(ValueError):
    """Raised when a directory is not a canonical, self-consistent sample."""


class SampleExistsError(FileExistsError):
    """Raised when generation would replace an existing sample."""


@dataclass(frozen=True)
class TaskSample:
    """Files and metadata that will become one canonical sample directory."""

    prompt: str
    input_video: Path
    target_video: Path
    metadata: Mapping[str, Any]


def canonical_json(value: Any) -> str:
    """Serialize a stable JSON value for logical identity and digests."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sample_fingerprint(metadata: Mapping[str, Any]) -> str:
    """Hash stable logical identity; pipeline provenance is excluded."""

    payload = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def assert_clean_worktree(repository_root: str | Path) -> None:
    """Reject formal generation from a dirty repository checkout."""

    result = subprocess.run(
        [
            "git",
            "-C",
            str(Path(repository_root)),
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


def resolve_clean_commit(repository_root: str | Path) -> str:
    """Return the exact formal-generation commit after proving cleanliness."""

    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(Path(repository_root)), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise SampleValidationError("git HEAD is not a full lowercase commit SHA")
    return commit


def resolve_development_commit(repository_root: str | Path) -> str:
    """Return HEAD for explicitly local-only development output."""

    result = subprocess.run(
        ["git", "-C", str(Path(repository_root)), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise SampleValidationError("git HEAD is not a full lowercase commit SHA")
    return commit


def _require_keys(value: Any, keys: list[str], *, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SampleValidationError(f"metadata.{field} must be an object")
    if set(value) != set(keys):
        raise SampleValidationError(
            f"metadata.{field} must contain exactly {', '.join(keys)}"
        )
    if list(value) != keys:
        raise SampleValidationError(
            f"metadata.{field} must use canonical order: {', '.join(keys)}"
        )
    return value


def validate_metadata(
    metadata: dict[str, Any],
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
) -> None:
    """Validate one formal Metadata Contract 1.2 record."""

    if not isinstance(metadata, dict):
        raise SampleValidationError("metadata must be an object")
    if set(metadata) != set(TOP_LEVEL_ORDER) or list(metadata) != TOP_LEVEL_ORDER:
        raise SampleValidationError(
            "metadata must contain the canonical shared fields in order"
        )
    if metadata["schema_version"] != METADATA_SCHEMA_CURRENT:
        raise SampleValidationError("metadata.schema_version must be 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise SampleValidationError("metadata.sample_id must equal the sample directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise SampleValidationError("metadata.sample_id must be a non-empty string")

    task = _require_keys(metadata["task"], ["id", "name", "modality"], field="task")
    if task["modality"] != "v2v":
        raise SampleValidationError("metadata.task.modality must equal v2v")
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise SampleValidationError("metadata.task id/name must be non-empty strings")

    source = _require_keys(
        metadata["source"],
        ["dataset", "split", "sample_id", "uri"],
        field="source",
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise SampleValidationError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise SampleValidationError("metadata.source.uri must use s3:// or generator://")

    media = _require_keys(metadata["media"], ["input", "target"], field="media")
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_keys(media[role], media_keys, field=f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise SampleValidationError(f"metadata.media.{role}.file is not canonical")
        if (
            not isinstance(item["width"], int)
            or not isinstance(item["height"], int)
            or not isinstance(item["num_frames"], int)
            or isinstance(item["fps"], bool)
            or not isinstance(item["fps"], (int, float))
            or min(
                item["width"],
                item["height"],
                item["num_frames"],
                float(item["fps"]),
            )
            <= 0
        ):
            raise SampleValidationError(f"metadata.media.{role} values must be positive")

    pipeline = _require_keys(
        metadata["pipeline"], ["name", "version", "commit"], field="pipeline"
    )
    if not all(
        isinstance(pipeline[key], str) and pipeline[key] for key in ("name", "version")
    ):
        raise SampleValidationError("metadata.pipeline name/version must be non-empty")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise SampleValidationError(
            "metadata.pipeline.commit must be a full lowercase 40-character SHA"
        )
    if expected_commit is not None and commit != expected_commit:
        raise SampleValidationError(
            "metadata.pipeline.commit does not match the expected generation commit"
        )

    if not isinstance(metadata["optional"], dict):
        raise SampleValidationError("metadata.optional must be an object")
    identity = _require_keys(
        metadata["identity"], ["sample_fingerprint"], field="identity"
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise SampleValidationError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != sample_fingerprint(metadata):
        raise SampleValidationError(
            "sample_fingerprint does not match task/source/optional"
        )


def validate_metadata_set(
    paths: Iterable[str | Path], *, expected_commit: str
) -> dict[str, Any]:
    """Validate a non-empty Metadata 1.2 set against one exact commit."""

    if not FULL_COMMIT.fullmatch(expected_commit):
        raise SampleValidationError("expected_commit must be a full lowercase SHA")
    commits: set[str] = set()
    count = 0
    for item in paths:
        path = Path(item)
        metadata = json.loads(path.read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=path.parent.name if path.name == "metadata.json" else None,
            expected_commit=expected_commit,
        )
        commits.add(metadata["pipeline"]["commit"])
        count += 1
    if count == 0 or commits != {expected_commit}:
        raise SampleValidationError("metadata set is empty, mixed, or falsely bound")
    return {
        "schema": "tv2v-metadata-audit/1",
        "metadata_count": count,
        "expected_commit": expected_commit,
        "observed_commits": sorted(commits),
        "valid": True,
    }


def _media_info_ffprobe(video_path: Path) -> dict[str, Any] | None:
    executable = shutil.which("ffprobe")
    if executable is None:
        return None
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            (
                "stream=codec_name,pix_fmt,width,height,avg_frame_rate,"
                "nb_read_frames,nb_frames,duration"
            ),
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise SampleValidationError(f"{video_path} must have exactly one video stream")
    stream = streams[0]
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    fps = float(numerator) / float(denominator)
    return {
        "file": video_path.name,
        "codec": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "num_frames": int(stream.get("nb_read_frames") or stream.get("nb_frames")),
        "duration_seconds": float(
            stream.get("duration") or payload.get("format", {}).get("duration")
        ),
    }


def _media_info_fallback(video_path: Path) -> dict[str, Any]:
    """Portable complete-decode fallback used when ffprobe is unavailable."""

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    header = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
    ).stderr
    video_lines = [line for line in header.splitlines() if " Video: " in line]
    if len(video_lines) != 1:
        raise SampleValidationError(f"{video_path} must have exactly one video stream")
    match = re.search(
        r"Video:\s+([^,\s]+)(?:\s+\([^)]+\))*\s*,\s+([^,\s(]+)",
        video_lines[0],
    )
    if match is None:
        raise SampleValidationError(f"could not parse FFmpeg video header: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise SampleValidationError(f"OpenCV could not open {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        frames += 1
    capture.release()
    if min(width, height, fps, frames) <= 0:
        raise SampleValidationError(f"{video_path} has invalid media properties")
    return {
        "file": video_path.name,
        "codec": match.group(1),
        "pix_fmt": match.group(2),
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": frames,
        "duration_seconds": frames / fps,
    }


def media_info(video_path: Path) -> dict[str, Any]:
    """Return independently measured properties for one encoded video."""

    path = Path(video_path)
    if not path.is_file() or path.stat().st_size == 0:
        raise SampleValidationError(f"video is missing or empty: {path}")
    try:
        info = _media_info_ffprobe(path)
    except (json.JSONDecodeError, KeyError, subprocess.CalledProcessError, ValueError) as exc:
        raise SampleValidationError(f"ffprobe could not inspect {path}: {exc}") from exc
    return info if info is not None else _media_info_fallback(path)


def validate_sample(
    sample_directory: Path,
    *,
    expected_sample_id: str | None = None,
    expected_commit: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate strict layout, Metadata 1.2, and both H.264 videos."""

    directory = Path(sample_directory)
    if not directory.is_dir():
        raise SampleValidationError(f"sample directory does not exist: {directory}")
    actual = {entry.name for entry in directory.iterdir()}
    if actual != EXPECTED_FILES:
        raise SampleValidationError(
            f"{directory} must contain exactly {sorted(EXPECTED_FILES)}, found {sorted(actual)}"
        )
    for name in EXPECTED_FILES:
        path = directory / name
        if not path.is_file() or path.stat().st_size == 0:
            raise SampleValidationError(f"required sample file is missing or empty: {path}")
    if not (directory / "prompt.txt").read_text(encoding="utf-8").strip():
        raise SampleValidationError("prompt.txt must contain a non-empty instruction")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or directory.name,
        expected_commit=expected_commit,
    )
    measured = {
        "input": media_info(directory / "input_video.mp4"),
        "target": media_info(directory / "target_video.mp4"),
    }
    for role, info in measured.items():
        if info["codec"] != "h264" or info["pix_fmt"] != "yuv420p":
            raise SampleValidationError(
                f"{role}_video.mp4 must be H.264/yuv420p, got "
                f"{info['codec']}/{info['pix_fmt']}"
            )
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if declared[key] != info[key]:
                raise SampleValidationError(
                    f"metadata.media.{role}.{key} does not match encoded media"
                )
        if abs(float(declared["fps"]) - float(info["fps"])) > 0.01:
            raise SampleValidationError(
                f"metadata.media.{role}.fps does not match encoded media"
            )
    return measured


def write_sample(sample: TaskSample, output_directory: Path) -> Path:
    """Atomically publish one sample while refusing every overwrite."""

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
        (staging / "prompt.txt").write_text(
            sample.prompt.strip() + "\n", encoding="utf-8"
        )
        (staging / "metadata.json").write_text(
            json.dumps(dict(sample.metadata), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            staging,
            expected_sample_id=output.name,
            expected_commit=sample.metadata["pipeline"]["commit"],
        )
        os.replace(staging, output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return output


def temporary_directory(prefix: str) -> tempfile.TemporaryDirectory[str]:
    """Create temporary media outside the output tree."""

    return tempfile.TemporaryDirectory(prefix=prefix)
