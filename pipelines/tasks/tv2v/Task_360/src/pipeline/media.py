"""Deterministic H.264 encoding and strict media inspection."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from .config import FPS, OUTPUT_SIZE, VIDEO_CRF


def encode_video(frames: Iterable[Image.Image], output: Path) -> int:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{OUTPUT_SIZE}x{OUTPUT_SIZE}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(VIDEO_CRF),
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-movflags",
        "+faststart",
        str(output),
    ]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    count = 0
    assert process.stdin is not None
    try:
        for frame in frames:
            if frame.mode != "RGB" or frame.size != (OUTPUT_SIZE, OUTPUT_SIZE):
                raise ValueError("encoder received non-canonical frame")
            process.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
            count += 1
        process.stdin.close()
        process.stdin = None
        _, error = process.communicate()
    except BaseException:
        process.kill()
        process.wait()
        raise
    if process.returncode != 0:
        raise RuntimeError(error.decode("utf-8", errors="replace"))
    if count == 0:
        raise ValueError("cannot encode an empty video")
    return count


def probe_video(path: Path) -> dict[str, int | float | str]:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(result.stdout)
    videos = [s for s in data["streams"] if s["codec_type"] == "video"]
    audios = [s for s in data["streams"] if s["codec_type"] == "audio"]
    if len(videos) != 1 or audios:
        raise ValueError(f"{path} must have one video stream and no audio")
    stream = videos[0]
    frames = stream.get("nb_frames")
    if frames is None:
        raise ValueError(f"{path} has no exact frame count")
    fps = float(Fraction(stream["avg_frame_rate"]))
    record = {
        "codec": stream["codec_name"],
        "pixel_format": stream["pix_fmt"],
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "num_frames": int(frames),
        "duration": float(stream.get("duration", data["format"]["duration"])),
    }
    if (
        record["codec"] != "h264"
        or record["pixel_format"] != "yuv420p"
        or record["width"] != OUTPUT_SIZE
        or record["height"] != OUTPUT_SIZE
        or record["fps"] != FPS
    ):
        raise ValueError(f"non-canonical media: {path}: {record}")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    return record
