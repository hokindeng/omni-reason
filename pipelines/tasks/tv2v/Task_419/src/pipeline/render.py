"""Deterministic dBZ palette rendering and H.264 encoding."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import COLORS_RGB, FPS, HEIGHT, LEVELS_DBZ, MISSING_COLOR_RGB, WIDTH


def render(values: np.ndarray, missing: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or missing.shape != values.shape:
        raise ValueError("reflectivity crop and missing mask shapes differ")
    levels = np.asarray(LEVELS_DBZ, dtype=np.float64)
    colors = np.asarray(COLORS_RGB, dtype=np.uint8)
    indices = np.digitize(values, levels, right=False)
    rgb = colors[indices]
    rgb[missing] = np.asarray(MISSING_COLOR_RGB, dtype=np.uint8)
    image = Image.fromarray(rgb, "RGB")
    scale = min(WIDTH / image.width, HEIGHT / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.BILINEAR,
    )
    canvas = Image.new("RGB", (WIDTH, HEIGHT), MISSING_COLOR_RGB)
    canvas.paste(resized, ((WIDTH - resized.width) // 2, (HEIGHT - resized.height) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def encode(frames: list[np.ndarray], output: Path) -> None:
    if output.exists():
        raise ValueError(f"refusing to overwrite video: {output}")
    if not frames or any(frame.shape != (HEIGHT, WIDTH, 3) for frame in frames):
        raise ValueError("unexpected rendered frame set")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS), "-i", "-", "-an", "-map_metadata", "-1",
        "-c:v", "libx264", "-threads", "1", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    payload = np.ascontiguousarray(np.stack(frames)).tobytes()
    result = subprocess.run(command, input=payload, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))


def probe(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-show_streams",
            "-show_format", "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip())
    data = json.loads(result.stdout)
    video = [item for item in data.get("streams", []) if item.get("codec_type") == "video"]
    audio = [item for item in data.get("streams", []) if item.get("codec_type") == "audio"]
    if len(video) != 1 or audio:
        raise ValueError(f"unexpected stream topology: {path}")
    stream = video[0]
    facts = {
        "file": path.name,
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "fps": float(FPS),
        "num_frames": int(stream.get("nb_read_frames", -1)),
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "duration_seconds": float(data.get("format", {}).get("duration", 0.0)),
    }
    if (
        facts["codec"] != "h264"
        or facts["pixel_format"] != "yuv420p"
        or facts["width"] != WIDTH
        or facts["height"] != HEIGHT
        or facts["num_frames"] != 24
        or abs(facts["duration_seconds"] - 3.0) > 0.02
    ):
        raise ValueError(f"video contract mismatch: {facts}")
    decode = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "null", "-"],
        capture_output=True,
        check=False,
    )
    if decode.returncode:
        raise ValueError(f"video decode failed: {path}")
    return facts
