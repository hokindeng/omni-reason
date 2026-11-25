"""Four-file sample writer bound to canonical Metadata Contract 1.2."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def canonical_fingerprint(task, source, optional) -> str:
    value = {"task": task, "source": source, "optional": optional}
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        stream = next(reader)
        frame_count = sum(1 for _ in reader)
    finally:
        reader.close()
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


def validate_sample(
    directory: Path, expected_commit: str | None = None,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    names = {path.name for path in directory.iterdir() if path.is_file()}
    if names != FILES:
        raise ValueError(f"four-file contract mismatch: {sorted(names)}")
    if any((directory / name).stat().st_size == 0 for name in FILES):
        raise ValueError("required file is empty")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if list(metadata) != [
        "schema_version", "sample_id", "task", "source", "media", "pipeline",
        "optional", "identity",
    ]:
        raise ValueError("metadata canonical order mismatch")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal samples require Metadata 1.2")
    if metadata["sample_id"] != (expected_sample_id or directory.name):
        raise ValueError("sample identity mismatch")
    commit = metadata["pipeline"]["commit"]
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("pipeline.commit must be a full lowercase SHA")
    if expected_commit and commit != expected_commit:
        raise ValueError("pipeline.commit mismatch")
    if metadata["identity"]["sample_fingerprint"] != canonical_fingerprint(
        metadata["task"], metadata["source"], metadata["optional"]
    ):
        raise ValueError("sample fingerprint mismatch")
    probes = {}
    for role in ("input", "target"):
        observed = probe_video(directory / f"{role}_video.mp4")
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
            raise ValueError(f"input/target {key} mismatch")
    if (directory / "input_video.mp4").read_bytes() == (
        directory / "target_video.mp4"
    ).read_bytes():
        raise ValueError("input and target must differ")
    return metadata


def write_sample(sample: TaskSample, output_root: Path) -> tuple[str, Path]:
    destination = output_root / sample.sample_id
    if destination.exists():
        metadata = validate_sample(destination, str(sample.pipeline["commit"]))
        if metadata["identity"]["sample_fingerprint"] != canonical_fingerprint(
            sample.task, sample.source, sample.optional
        ):
            raise ValueError(f"existing sample identity collision: {sample.sample_id}")
        expected_prompt = sample.prompt.rstrip() + "\n"
        if (destination / "prompt.txt").read_text(encoding="utf-8") != expected_prompt:
            raise ValueError(f"existing prompt collision: {sample.sample_id}")
        return "skipped", destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    try:
        shutil.copyfile(sample.input_video, temporary / "input_video.mp4")
        shutil.copyfile(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(
            sample.prompt.rstrip() + "\n", encoding="utf-8"
        )
        media_keys = ("file", "width", "height", "fps", "num_frames")
        probes = {
            role: probe_video(temporary / f"{role}_video.mp4")
            for role in ("input", "target")
        }
        metadata = {
            "schema_version": "1.2",
            "sample_id": sample.sample_id,
            "task": dict(sample.task),
            "source": dict(sample.source),
            "media": {
                role: {key: probes[role][key] for key in media_keys}
                for role in ("input", "target")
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
