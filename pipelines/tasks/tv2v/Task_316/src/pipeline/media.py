"""Deterministic aligned MP4 encoding for Task 316."""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

import imageio_ffmpeg
import numpy as np


def _encoder(destination: Path, *, width: int, height: int, fps: float):
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite video: {destination}")
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError("video width, height, and FPS must be positive")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-n",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        format(float(fps), ".12g"),
        "-i",
        "-",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _validated_frame(frame, *, width: int, height: int, role: str) -> np.ndarray:
    value = np.asarray(frame)
    if value.shape != (height, width, 3) or value.dtype != np.uint8:
        raise ValueError(f"{role} frame must be HxWx3 uint8 BGR")
    return np.ascontiguousarray(value)


def encode_aligned_pair(
    frames: Iterable[tuple[np.ndarray, np.ndarray]],
    input_path: str | Path,
    target_path: str | Path,
    *,
    width: int,
    height: int,
    fps: float,
) -> int:
    """Encode same-order Input/Target frames using one frozen codec command."""

    input_path = Path(input_path)
    target_path = Path(target_path)
    input_process = _encoder(input_path, width=width, height=height, fps=fps)
    target_process = _encoder(target_path, width=width, height=height, fps=fps)
    if input_process.stdin is None or target_process.stdin is None:
        raise RuntimeError("failed to open ffmpeg stdin")
    count = 0
    try:
        for source, target in frames:
            source = _validated_frame(source, width=width, height=height, role="input")
            target = _validated_frame(target, width=width, height=height, role="target")
            input_process.stdin.write(source.tobytes())
            target_process.stdin.write(target.tobytes())
            count += 1
    except BaseException:
        input_process.stdin.close()
        target_process.stdin.close()
        input_process.wait()
        target_process.wait()
        if input_process.stderr is not None:
            input_process.stderr.close()
        if target_process.stderr is not None:
            target_process.stderr.close()
        raise
    input_process.stdin.close()
    target_process.stdin.close()
    input_status = input_process.wait()
    target_status = target_process.wait()
    input_error = b"" if input_process.stderr is None else input_process.stderr.read()
    target_error = b"" if target_process.stderr is None else target_process.stderr.read()
    if input_process.stderr is not None:
        input_process.stderr.close()
    if target_process.stderr is not None:
        target_process.stderr.close()
    if input_status != 0 or target_status != 0:
        detail = (input_error + b"\n" + target_error).decode("utf-8", errors="replace")
        raise RuntimeError(
            f"ffmpeg failed: input={input_status} target={target_status}: {detail.strip()}"
        )
    if count == 0:
        raise ValueError("cannot encode an empty aligned pair")
    return count
