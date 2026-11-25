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


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_fingerprint(task: Mapping[str, Any], source: Mapping[str, Any], optional: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical({"task": task, "source": source, "optional": optional})).hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,nb_read_frames,nb_frames,pix_fmt,codec_name",
        "-of", "json", str(path),
    ]
    raw = json.loads(subprocess.check_output(command, text=True))
    if len(raw.get("streams", [])) != 1:
        raise ValueError(f"expected one video stream: {path}")
    stream = raw["streams"][0]
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    frames = stream.get("nb_frames")
    if not frames or frames == "N/A":
        count_command = command.copy()
        count_command.insert(5, "-count_frames")
        counted = json.loads(subprocess.check_output(count_command, text=True))["streams"][0]
        frames = counted.get("nb_read_frames")
    if not frames or frames == "N/A":
        raise ValueError(f"could not determine frame count: {path}")
    return {
        "file": path.name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(int(numerator) / int(denominator)),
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


def _metadata(sample: TaskSample, input_media: Mapping[str, Any], target_media: Mapping[str, Any]) -> dict[str, Any]:
    canonical_media_keys = ("file", "width", "height", "fps", "num_frames")
    return {
        "schema_version": "1.2",
        "sample_id": sample.sample_id,
        "task": dict(sample.task),
        "source": dict(sample.source),
        "media": {
            "input": {key: input_media[key] for key in canonical_media_keys},
            "target": {key: target_media[key] for key in canonical_media_keys},
        },
        "pipeline": dict(sample.pipeline),
        "optional": dict(sample.optional),
        "identity": {
            "sample_fingerprint": canonical_fingerprint(sample.task, sample.source, sample.optional)
        },
    }


def validate_sample(
    directory: Path,
    expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    for name in FILES:
        if (directory / name).stat().st_size == 0:
            raise ValueError(f"empty required file: {name}")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    required_sample_id = expected_sample_id or directory.name
    if metadata.get("schema_version") != "1.2" or metadata.get("sample_id") != required_sample_id:
        raise ValueError("Metadata 1.2 identity mismatch")
    if list(metadata) != ["schema_version", "sample_id", "task", "source", "media", "pipeline", "optional", "identity"]:
        raise ValueError("metadata canonical presentation order mismatch")
    commit = metadata.get("pipeline", {}).get("commit", "")
    if len(commit) != 40 or commit.lower() != commit or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("pipeline.commit must be 40-character lowercase SHA")
    if expected_commit and commit != expected_commit:
        raise ValueError("pipeline.commit does not bind expected producing commit")
    fingerprint = canonical_fingerprint(metadata["task"], metadata["source"], metadata["optional"])
    if metadata.get("identity", {}).get("sample_fingerprint") != fingerprint:
        raise ValueError("sample fingerprint mismatch")
    for role, filename in (("input", "input_video.mp4"), ("target", "target_video.mp4")):
        observed = probe_video(directory / filename)
        declared = metadata["media"][role]
        for key in ("file", "width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} media {key} mismatch")
        if abs(observed["fps"] - float(declared["fps"])) > 1e-6:
            raise ValueError(f"{role} media fps mismatch")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, expected_commit=str(sample.pipeline["commit"]))
        expected_fingerprint = canonical_fingerprint(sample.task, sample.source, sample.optional)
        if metadata["identity"]["sample_fingerprint"] != expected_fingerprint:
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        if (destination / "prompt.txt").read_text(encoding="utf-8") != sample.prompt.rstrip() + "\n":
            raise ValueError(f"existing sample Prompt collision: {sample.sample_id}")
        return "skipped", destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt.rstrip() + "\n", encoding="utf-8")
        metadata = _metadata(
            sample,
            probe_video(temporary / "input_video.mp4"),
            probe_video(temporary / "target_video.mp4"),
        )
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        validate_sample(
            temporary,
            expected_commit=str(sample.pipeline["commit"]),
            expected_sample_id=sample.sample_id,
        )
        os.rename(temporary, destination)
        return "written", destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
