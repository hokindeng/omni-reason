"""Deterministic PNG-sequence to MP4 conversion and probing."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from src.config import (
    ENCODER_CODEC,
    ENCODER_PIXEL_FORMAT,
    ENCODER_PRESET,
    ENCODER_QUANTIZER,
)

FRAME_NAME = re.compile(r"^([0-9]{4})\.png$")


def validate_frame_window(frames: list[Path]) -> tuple[Path, int]:
    if not frames:
        raise ValueError("frame window is empty")
    directories = {path.resolve().parent for path in frames}
    if len(directories) != 1:
        raise ValueError("frame window must come from one directory")
    numbers: list[int] = []
    for path in frames:
        match = FRAME_NAME.fullmatch(path.name)
        if match is None or not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"invalid source frame: {path}")
        numbers.append(int(match.group(1)))
    expected = list(range(numbers[0], numbers[0] + len(numbers)))
    if numbers != expected:
        raise ValueError("frame window must be ordered and contiguous")
    return frames[0].parent, numbers[0]


def encode_frames(frames: list[Path], output: Path, fps: int) -> None:
    directory, start = validate_frame_window(frames)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-framerate", str(fps),
            "-start_number", str(start), "-i", str(directory / "%04d.png"),
            "-an", "-threads", "1", "-c:v", ENCODER_CODEC,
            "-preset", ENCODER_PRESET, "-qp", str(ENCODER_QUANTIZER),
            "-pix_fmt", ENCODER_PIXEL_FORMAT, "-colorspace", "bt709",
            "-color_primaries", "bt709", "-color_trc", "bt709",
            "-color_range", "tv", "-movflags", "+faststart",
            "-frames:v", str(len(frames)), str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        output.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()}")
    observed = probe_video(output)
    if observed["fps"] != float(fps) or observed["num_frames"] != len(frames):
        output.unlink(missing_ok=True)
        raise ValueError(f"encoded media contract drift: {observed}")


def probe_video(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(numerator) / float(denominator),
        "num_frames": int(stream["nb_read_frames"]),
    }
