"""Deterministic MP4 writer and decoder-level verifier."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import imageio_ffmpeg
import numpy as np


def write_video(path: Path, frames: Iterable[np.ndarray], fps: float) -> dict[str, int | float]:
    materialized = [np.asarray(frame, dtype=np.uint8) for frame in frames]
    if not materialized:
        raise ValueError("cannot encode an empty video")
    height, width, channels = materialized[0].shape
    if channels != 3 or any(frame.shape != (height, width, 3) for frame in materialized):
        raise ValueError("all frames must have identical RGB geometry")
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (width, height),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for frame in materialized:
            writer.send(frame.tobytes())
    finally:
        writer.close()
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("video encoder produced no output")
    return {"width": width, "height": height, "fps": float(fps), "num_frames": len(materialized)}


def decoded_frame_count(path: Path) -> int:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    reader.__next__()  # metadata
    count = 0
    try:
        for _ in reader:
            count += 1
    finally:
        reader.close()
    return count
