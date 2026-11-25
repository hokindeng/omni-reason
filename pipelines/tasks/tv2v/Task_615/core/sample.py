"""Task 615 four-file sample writer and media validator."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from .base import compute_sample_fingerprint, validate_metadata

CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rate(value: str) -> float:
    if value in {"", "0/0", "N/A"}:
        raise ValueError(f"invalid media rate: {value!r}")
    return float(Fraction(value))


def probe_video(path: Path, ffprobe: str = "ffprobe") -> dict[str, Any]:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            (
                "stream=index,codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,"
                "nb_read_frames,color_range,color_space,color_transfer,color_primaries:"
                "format=duration"
            ),
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1 or streams[0].get("codec_type") != "video":
        raise ValueError(f"expected exactly one video stream and no audio: {path}")
    stream = streams[0]
    try:
        frames = int(stream["nb_read_frames"])
        width = int(stream["width"])
        height = int(stream["height"])
        duration = float(payload["format"]["duration"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"incomplete ffprobe result: {path}") from exc
    return {
        "file": path.name,
        "width": width,
        "height": height,
        "fps": _rate(stream["avg_frame_rate"]),
        "num_frames": frames,
        "duration": duration,
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "color_range": stream.get("color_range"),
        "color_space": stream.get("color_space"),
        "color_transfer": stream.get("color_transfer"),
        "color_primaries": stream.get("color_primaries"),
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


def validate_sample(
    directory: Path,
    *,
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
    ffprobe: str = "ffprobe",
) -> dict[str, Any]:
    directory = Path(directory)
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != CANONICAL_FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in CANONICAL_FILES):
        raise ValueError("required sample file is empty")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    if not prompt or prompt.endswith("\n"):
        raise ValueError("Prompt must be non-empty and have no trailing newline")
    probes: dict[str, dict[str, Any]] = {}
    for role in ("input", "target"):
        observed = probe_video(directory / f"{role}_video.mp4", ffprobe)
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from Metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} FPS differs from Metadata")
        if observed["codec"] != "h264" or observed["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} must be H.264/yuv420p")
        if (
            observed["color_range"] != "tv"
            or observed["color_space"] != "bt709"
            or observed["color_transfer"] != "bt709"
            or observed["color_primaries"] != "bt709"
        ):
            raise ValueError(f"{role} must be explicitly tagged BT.709 limited range")
        if (
            observed["width"] != 512
            or observed["height"] != 512
            or observed["num_frames"] != 64
            or abs(observed["fps"] - 24.0) > 1e-9
            or abs(observed["duration"] - 64 / 24) > 0.002
        ):
            raise ValueError(f"{role} violates the frozen Task 615 media contract")
        probes[role] = observed
    for key in ("width", "height", "fps", "num_frames"):
        if probes["input"][key] != probes["target"][key]:
            raise ValueError(f"Input/Target {key} mismatch")
    if sha256_file(directory / "input_video.mp4") == sha256_file(
        directory / "target_video.mp4"
    ):
        raise ValueError("Input and Target videos must differ")
    expected_hashes = metadata["optional"].get("output_sha256")
    observed_hashes = {
        "input_video.mp4": sha256_file(directory / "input_video.mp4"),
        "target_video.mp4": sha256_file(directory / "target_video.mp4"),
        "prompt.txt": sha256_file(directory / "prompt.txt"),
    }
    if expected_hashes != observed_hashes:
        raise ValueError("output SHA-256 values mismatch")
    return metadata


def write_sample(
    sample: TaskSample,
    output_root: Path,
    *,
    ffprobe: str = "ffprobe",
) -> tuple[str, Path]:
    output_root = Path(output_root)
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(
            destination,
            expected_commit=str(sample.pipeline["commit"]),
            expected_sample_id=sample.sample_id,
            ffprobe=ffprobe,
        )
        expected_optional = dict(sample.optional)
        expected_optional["output_sha256"] = metadata["optional"]["output_sha256"]
        expected_identity = {
            "task": dict(sample.task),
            "source": dict(sample.source),
            "optional": expected_optional,
        }
        expected_fingerprint = compute_sample_fingerprint(
            {
                **expected_identity,
                "schema_version": "1.2",
                "sample_id": sample.sample_id,
                "media": metadata["media"],
                "pipeline": dict(sample.pipeline),
                "identity": {"sample_fingerprint": "0" * 64},
            }
        )
        if metadata["identity"]["sample_fingerprint"] != expected_fingerprint:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != sample.prompt:
            raise ValueError(f"existing Prompt collision: {sample.sample_id}")
        return "skipped", destination

    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt, encoding="utf-8")
        input_media = probe_video(temporary / "input_video.mp4", ffprobe)
        target_media = probe_video(temporary / "target_video.mp4", ffprobe)
        media_keys = ("file", "width", "height", "fps", "num_frames")
        optional = dict(sample.optional)
        optional["output_sha256"] = {
            "input_video.mp4": sha256_file(temporary / "input_video.mp4"),
            "target_video.mp4": sha256_file(temporary / "target_video.mp4"),
            "prompt.txt": sha256_file(temporary / "prompt.txt"),
        }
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
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            temporary,
            expected_commit=str(sample.pipeline["commit"]),
            expected_sample_id=sample.sample_id,
            ffprobe=ffprobe,
        )
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
