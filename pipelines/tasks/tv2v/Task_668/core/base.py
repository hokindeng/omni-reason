"""Task-agnostic four-file and Metadata 1.2 helpers."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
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


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_fingerprint(task: Mapping[str, Any], source: Mapping[str, Any], optional: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json({"task": task, "source": source, "optional": optional})).hexdigest()


def _require_keys(value: Any, keys: list[str], *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"metadata.{field} must be an object")
    if list(value) != keys:
        raise ValueError(f"metadata.{field} must use exact canonical keys/order: {', '.join(keys)}")
    return value


def validate_metadata(
    metadata: Mapping[str, Any],
    *,
    sample_id: str,
    expected_commit: str | None = None,
) -> None:
    _require_keys(metadata, TOP_LEVEL_ORDER, field="top-level")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal samples require Metadata 1.2")
    if metadata["sample_id"] != sample_id or not sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")

    task = _require_keys(metadata["task"], ["id", "name", "modality"], field="task")
    if task["modality"] != "v2v":
        raise ValueError("metadata.task.modality must equal v2v")
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValueError("metadata.task id/name must be non-empty strings")

    source = _require_keys(
        metadata["source"], ["dataset", "split", "sample_id", "uri"], field="source"
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith("s3://"):
        raise ValueError("pipeline source URI must use s3://")

    media = _require_keys(metadata["media"], ["input", "target"], field="media")
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_keys(media[role], media_keys, field=f"media.{role}")
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        if (
            not isinstance(item["width"], int)
            or not isinstance(item["height"], int)
            or not isinstance(item["num_frames"], int)
            or isinstance(item["fps"], bool)
            or not isinstance(item["fps"], (int, float))
            or min(item["width"], item["height"], item["num_frames"], float(item["fps"])) <= 0
        ):
            raise ValueError(f"metadata.media.{role} values must be positive")

    pipeline = _require_keys(metadata["pipeline"], ["name", "version", "commit"], field="pipeline")
    if not all(isinstance(pipeline[key], str) and pipeline[key] for key in ("name", "version")):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    if not isinstance(pipeline["commit"], str) or not FULL_COMMIT.fullmatch(pipeline["commit"]):
        raise ValueError("pipeline.commit must be a full lowercase 40-character SHA")
    if expected_commit and pipeline["commit"] != expected_commit:
        raise ValueError("pipeline.commit does not bind the producing commit")

    if not isinstance(metadata["optional"], dict):
        raise TypeError("metadata.optional must be an object")
    identity = _require_keys(metadata["identity"], ["sample_fingerprint"], field="identity")
    if not isinstance(identity["sample_fingerprint"], str) or not FINGERPRINT.fullmatch(identity["sample_fingerprint"]):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    expected = canonical_fingerprint(task, source, metadata["optional"])
    if identity["sample_fingerprint"] != expected:
        raise ValueError("sample fingerprint mismatch")


def probe_video(path: Path) -> dict[str, Any]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        stream = next(reader)
        frame_count = sum(1 for _ in reader)
    finally:
        reader.close()
    if frame_count <= 0:
        raise ValueError(f"could not decode frames: {path}")
    width, height = stream["size"]
    return {
        "file": path.name,
        "width": int(width),
        "height": int(height),
        "fps": float(stream["fps"]),
        "num_frames": frame_count,
        "codec": str(stream.get("codec", "")).split(" ", 1)[0],
        "pixel_format": str(stream.get("pix_fmt", "")).split("(", 1)[0],
    }


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    task: Mapping[str, Any]
    source: Mapping[str, Any]
    pipeline: Mapping[str, Any]
    optional: Mapping[str, Any]


def validate_sample(directory: Path, expected_commit: str | None = None, expected_sample_id: str | None = None) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in FILES):
        raise ValueError("required file is empty")
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip() or not prompt.endswith("\n") or prompt.endswith("\n\n"):
        raise ValueError("Prompt must be non-empty UTF-8 ending in exactly one newline")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or directory.name,
        expected_commit=expected_commit,
    )
    probes: dict[str, dict[str, Any]] = {}
    for role, filename in (("input", "input_video.mp4"), ("target", "target_video.mp4")):
        observed = probe_video(directory / filename)
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} FPS differs from metadata")
        if not observed["codec"].startswith("h264") or observed["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} must be H.264/yuv420p")
        probes[role] = observed
    for key in ("width", "height", "fps", "num_frames"):
        if probes["input"][key] != probes["target"][key]:
            raise ValueError(f"Input/Target {key} mismatch")
    if (directory / "input_video.mp4").read_bytes() == (directory / "target_video.mp4").read_bytes():
        raise ValueError("Input and annotated Target must differ")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]), sample.sample_id)
        expected = canonical_fingerprint(sample.task, sample.source, sample.optional)
        if metadata["identity"]["sample_fingerprint"] != expected:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != sample.prompt.rstrip() + "\n":
            raise ValueError(f"existing Prompt collision: {sample.sample_id}")
        return "skipped", destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt.rstrip() + "\n", encoding="utf-8")
        input_media = probe_video(temporary / "input_video.mp4")
        target_media = probe_video(temporary / "target_video.mp4")
        media_keys = ("file", "width", "height", "fps", "num_frames")
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample.sample_id,
            "task": dict(sample.task),
            "source": dict(sample.source),
            "media": {
                "input": {key: input_media[key] for key in media_keys},
                "target": {key: target_media[key] for key in media_keys},
            },
            "pipeline": dict(sample.pipeline),
            "optional": dict(sample.optional),
            "identity": {"sample_fingerprint": canonical_fingerprint(sample.task, sample.source, sample.optional)},
        }
        (temporary / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        validate_sample(temporary, str(sample.pipeline["commit"]), sample.sample_id)
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
