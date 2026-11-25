from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    FPS,
    FRAME_COUNT,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    PROMPT,
    TARGET_HEIGHT,
    TARGET_WIDTH,
)
from .media_tools import ffmpeg_binary, ffprobe_binary


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def _probe(path: Path) -> dict[str, Any] | None:
    executable = ffprobe_binary()
    if executable is None:
        return None
    command = [
        executable,
        "-v",
        "error",
        "-count_frames",
        "-show_entries",
        "stream=codec_type,codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    return json.loads(subprocess.check_output(command, text=True, encoding="utf-8"))


def _validate_video(path: Path, width: int, height: int) -> None:
    probe = _probe(path)
    if probe is not None:
        streams = probe.get("streams", [])
        videos = [stream for stream in streams if stream.get("codec_type") == "video"]
        audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
        if len(videos) != 1 or audios:
            raise ValueError(f"{path.name} must contain one video stream and no audio")
        stream = videos[0]
        if (stream.get("width"), stream.get("height")) != (width, height):
            raise ValueError(f"{path.name} geometry mismatch")
        if Fraction(stream.get("r_frame_rate", "0/1")) != Fraction(FPS, 1):
            raise ValueError(f"{path.name} FPS mismatch")
        if int(stream.get("nb_read_frames", 0)) != FRAME_COUNT:
            raise ValueError(f"{path.name} frame-count mismatch")
        if stream.get("codec_name") != "h264" or stream.get("pix_fmt") != "yuv420p":
            raise ValueError(f"{path.name} must be H.264 yuv420p")
        return

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode {path.name}")
    observed_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    observed_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    observed_fps = capture.get(cv2.CAP_PROP_FPS)
    count = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        count += 1
    capture.release()
    if (observed_width, observed_height) != (width, height):
        raise ValueError(f"{path.name} geometry mismatch")
    if abs(observed_fps - FPS) > 1e-6 or count != FRAME_COUNT:
        raise ValueError(f"{path.name} FPS/frame-count mismatch")
    result = subprocess.run(
        [ffmpeg_binary(), "-hide_banner", "-i", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stream_lines = [line for line in result.stderr.splitlines() if "Stream #" in line]
    videos = [line for line in stream_lines if "Video:" in line]
    audios = [line for line in stream_lines if "Audio:" in line]
    if len(videos) != 1 or audios or "h264" not in videos[0] or "yuv420p" not in videos[0]:
        raise ValueError(f"{path.name} must contain one H.264 yuv420p stream and no audio")


def validate_sample(directory: Path, expected_commit: str, sample_id: str) -> None:
    if not directory.is_dir():
        raise ValueError(f"sample directory does not exist: {directory}")
    if {path.name for path in directory.iterdir()} != CANONICAL_FILES:
        raise ValueError(f"sample does not contain exactly four canonical files: {directory}")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("prompt.txt drift")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    _validate_video(directory / "input_video.mp4", INPUT_WIDTH, INPUT_HEIGHT)
    _validate_video(directory / "target_video.mp4", TARGET_WIDTH, TARGET_HEIGHT)


def build_metadata(
    sample_id: str,
    commit: str,
    task: dict[str, str],
    source: dict[str, str],
    pipeline: dict[str, str],
    optional: dict[str, Any],
) -> dict[str, Any]:
    metadata = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": task,
        "source": source,
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": INPUT_WIDTH,
                "height": INPUT_HEIGHT,
                "fps": FPS,
                "num_frames": FRAME_COUNT,
            },
            "target": {
                "file": "target_video.mp4",
                "width": TARGET_WIDTH,
                "height": TARGET_HEIGHT,
                "fps": FPS,
                "num_frames": FRAME_COUNT,
            },
        },
        "pipeline": {**pipeline, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def write_sample(
    destination: Path,
    input_video: Path,
    target_video: Path,
    metadata: dict[str, Any],
) -> str:
    if destination.exists():
        validate_sample(destination, metadata["pipeline"]["commit"], metadata["sample_id"])
        return "skipped"
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=str(destination.parent))
    )
    try:
        shutil.copyfile(input_video, staging / "input_video.mp4")
        shutil.copyfile(target_video, staging / "target_video.mp4")
        (staging / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8", newline="\n")
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        validate_sample(staging, metadata["pipeline"]["commit"], metadata["sample_id"])
        try:
            os.replace(staging, destination)
        except OSError:
            if destination.exists():
                validate_sample(
                    destination, metadata["pipeline"]["commit"], metadata["sample_id"]
                )
                return "skipped"
            raise
        return "written"
    finally:
        if staging.exists():
            shutil.rmtree(staging)
