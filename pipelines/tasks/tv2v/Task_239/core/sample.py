"""Task-agnostic four-file media and atomic local-write helpers."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from core.base import compute_sample_fingerprint, validate_metadata


FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def probe_video(path: Path) -> dict[str, Any]:
    import cv2
    import imageio_ffmpeg

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {path}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        frame_count += 1
    capture.release()
    if frame_count <= 0:
        raise ValueError(f"could not decode frames: {path}")
    probe = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
    )
    descriptor = probe.stderr.decode("utf-8", errors="replace")
    match = re.search(r"Video:\s*([^,\s]+).*?\b(yuv[0-9a-z]+)\b", descriptor)
    if match is None:
        raise ValueError(f"could not identify video codec/pixel format: {path}")
    return {
        "file": path.name,
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": frame_count,
        "codec": match.group(1),
        "pixel_format": match.group(2),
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
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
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
        if not observed["codec"].startswith("h264") or not observed[
            "pixel_format"
        ].startswith("yuv420p"):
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
        expected_fingerprint = compute_sample_fingerprint(
            {
                "task": dict(sample.task),
                "source": dict(sample.source),
                "optional": dict(sample.optional),
            }
        )
        if metadata["identity"]["sample_fingerprint"] != expected_fingerprint:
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
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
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
