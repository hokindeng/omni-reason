"""Deterministic SEVIR VIL palette and H.264 encoding."""

from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .config import FPS, HEIGHT, WIDTH

# Exact official SEVIR encoded-VIL BoundaryNorm behavior. The duplicate gray
# entries represent the under-range and first [16, 31) interval; 255 is the
# official over-color.
_COLORS = np.asarray(
    [
        (77, 77, 77),
        (77, 77, 77),
        (40, 190, 40),
        (25, 150, 25),
        (10, 105, 10),
        (10, 75, 10),
        (245, 245, 0),
        (237, 172, 0),
        (240, 110, 0),
        (160, 0, 0),
        (231, 0, 255),
    ],
    dtype=np.uint8,
)
_BOUNDARIES = np.asarray(
    (16, 31, 59, 74, 100, 133, 160, 181, 219, 255), dtype=np.uint8
)


def colorize(frames: np.ndarray) -> np.ndarray:
    """Convert HxWxT encoded VIL to TxHxWx3 RGB without interpolation."""
    if frames.ndim != 3 or frames.shape[:2] != (HEIGHT, WIDTH):
        raise ValueError(f"unexpected VIL window shape: {frames.shape}")
    bins = np.searchsorted(_BOUNDARIES, frames, side="right")
    return np.ascontiguousarray(_COLORS[bins].transpose(2, 0, 1, 3))


def encode(frames: np.ndarray, output: Path) -> None:
    rgb = colorize(frames)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    result = subprocess.run(command, input=rgb.tobytes(), capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))
