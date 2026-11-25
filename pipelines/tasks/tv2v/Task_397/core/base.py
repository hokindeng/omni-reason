"""Task-agnostic four-file and Metadata 1.2 helpers."""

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

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_fingerprint(
    task: Mapping[str, Any], source: Mapping[str, Any], optional: Mapping[str, Any]
) -> str:
    return hashlib.sha256(
        canonical_json({"task": task, "source": source, "optional": optional})
    ).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    frame_count = int(stream.get("nb_read_frames") or stream.get("nb_frames") or 0)
    if frame_count <= 0:
        raise ValueError(f"could not decode frames: {path}")
    fps = Fraction(stream["avg_frame_rate"])
    if fps <= 0:
        raise ValueError(f"invalid FPS: {path}")
    return {
        "file": path.name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(fps),
        "num_frames": frame_count,
        "codec": str(stream.get("codec_name") or ""),
        "pixel_format": str(stream.get("pix_fmt") or ""),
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
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in FILES):
        raise ValueError("required file is empty")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    expected_order = [
        "schema_version",
        "sample_id",
        "task",
        "source",
        "media",
        "pipeline",
        "optional",
        "identity",
    ]
    if list(metadata) != expected_order:
        raise ValueError("metadata canonical presentation order mismatch")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal samples require Metadata 1.2")
    if metadata["sample_id"] != (expected_sample_id or directory.name):
        raise ValueError("Metadata sample identity mismatch")
    commit = metadata["pipeline"]["commit"]
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("pipeline.commit must be a full lowercase SHA")
    if expected_commit and commit != expected_commit:
        raise ValueError("pipeline.commit does not bind the producing commit")
    expected_fingerprint = canonical_fingerprint(
        metadata["task"], metadata["source"], metadata["optional"]
    )
    if metadata["identity"]["sample_fingerprint"] != expected_fingerprint:
        raise ValueError("sample fingerprint mismatch")
    probes: dict[str, dict[str, Any]] = {}
    for role, filename in (
        ("input", "input_video.mp4"),
        ("target", "target_video.mp4"),
    ):
        observed = probe_video(directory / filename)
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} FPS differs from metadata")
        if observed["codec"] != "h264" or observed["pixel_format"] != "yuv420p":
            raise ValueError(f"{role} must be H.264/yuv420p")
        probes[role] = observed
    for key in ("width", "height", "fps", "num_frames"):
        if probes["input"][key] != probes["target"][key]:
            raise ValueError(f"Input/Target {key} mismatch")
    if (directory / "input_video.mp4").read_bytes() == (
        directory / "target_video.mp4"
    ).read_bytes():
        raise ValueError("Input and annotated Target must differ")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]))
        fingerprint = canonical_fingerprint(sample.task, sample.source, sample.optional)
        if metadata["identity"]["sample_fingerprint"] != fingerprint:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        expected_prompt = sample.prompt.rstrip() + "\n"
        if (destination / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise ValueError(f"existing Prompt collision: {sample.sample_id}")
        return "skipped", destination

    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(
            sample.prompt.rstrip() + "\n", encoding="utf-8"
        )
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
            "identity": {
                "sample_fingerprint": canonical_fingerprint(
                    sample.task, sample.source, sample.optional
                )
            },
        }
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, str(sample.pipeline["commit"]), sample.sample_id)
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
