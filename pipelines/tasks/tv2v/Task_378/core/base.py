"""Task-agnostic four-file and Metadata 1.2 helpers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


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


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_read_frames,nb_frames,pix_fmt,codec_name",
        "-of",
        "json",
        str(path),
    ]
    streams = json.loads(subprocess.check_output(command, text=True)).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    frames = stream.get("nb_frames") or stream.get("nb_read_frames")
    if not frames or frames == "N/A":
        raise ValueError(f"could not count frames: {path}")
    return {
        "file": path.name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": int(numerator) / int(denominator),
        "num_frames": int(frames),
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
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
    if names != FILES or any(path.is_dir() for path in directory.iterdir()):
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
        raise ValueError("new output must use Metadata 1.2")
    expected_source_keys = {"dataset", "split", "sample_id", "uri"}
    if set(metadata.get("source", {})) != expected_source_keys:
        raise ValueError("Metadata 1.2 source fields mismatch")
    if metadata["sample_id"] != (expected_sample_id or directory.name):
        raise ValueError("Metadata sample identity mismatch")
    commit = metadata["pipeline"]["commit"]
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("pipeline.commit must be a full lowercase SHA")
    if expected_commit and commit != expected_commit:
        raise ValueError("pipeline.commit does not bind the producing commit")
    fingerprint = canonical_fingerprint(
        metadata["task"], metadata["source"], metadata["optional"]
    )
    if metadata["identity"]["sample_fingerprint"] != fingerprint:
        raise ValueError("sample fingerprint mismatch")

    probes: dict[str, dict[str, Any]] = {}
    for role, filename in (("input", "input_video.mp4"), ("target", "target_video.mp4")):
        observed = probe_video(directory / filename)
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-9:
            raise ValueError(f"{role} FPS differs from metadata")
        probes[role] = observed
    for key in ("width", "height", "fps", "num_frames"):
        if probes["input"][key] != probes["target"][key]:
            raise ValueError(f"Input/Target {key} mismatch")
    if (directory / "input_video.mp4").read_bytes() == (
        directory / "target_video.mp4"
    ).read_bytes():
        raise ValueError("degraded Input must differ from clean Target")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]))
        fingerprint = canonical_fingerprint(sample.task, sample.source, sample.optional)
        if metadata["identity"]["sample_fingerprint"] != fingerprint:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != (
            sample.prompt.rstrip() + "\n"
        ):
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
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        validate_sample(temporary, str(sample.pipeline["commit"]), sample.sample_id)
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
