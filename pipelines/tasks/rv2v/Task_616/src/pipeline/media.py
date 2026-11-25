"""Deterministic H.264 writing and exact media inspection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    fps: float
    num_frames: int
    codec_name: str
    pixel_format: str
    sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_video(path: Path, frames: np.ndarray, fps: float) -> None:
    if (
        frames.ndim != 4
        or frames.shape[-1] != 3
        or frames.dtype != np.uint8
        or not len(frames)
    ):
        raise ValueError("video frames must be non-empty uint8 RGB [time,height,width,3]")
    height, width = frames.shape[1:3]
    if width % 2 or height % 2 or fps <= 0:
        raise ValueError("H.264 yuv420p requires even geometry and positive fps")
    writer = imageio_ffmpeg.write_frames(
        str(path),
        size=(width, height),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        output_params=[
            "-preset",
            "medium",
            "-threads",
            "1",
            "-bf",
            "0",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
        ],
        macro_block_size=1,
    )
    writer.send(None)
    try:
        for frame in frames:
            writer.send(np.ascontiguousarray(frame).tobytes())
    finally:
        writer.close()


def inspect_video(path: Path) -> MediaInfo:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        metadata = next(reader)
    finally:
        # Close while ffmpeg is still live. imageio-ffmpeg 0.6 otherwise leaves
        # already-exited process pipes for Python 3.14 finalization.
        reader.close()
    count, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    width, height = (int(value) for value in metadata["size"])
    return MediaInfo(
        width=width,
        height=height,
        fps=float(metadata["fps"]),
        num_frames=count,
        codec_name=str(metadata.get("codec") or ""),
        pixel_format=str(metadata.get("pix_fmt") or "").split("(", 1)[0],
        sha256=sha256_file(path),
    )


def assert_video(
    path: Path, *, width: int, height: int, fps: float, num_frames: int
) -> MediaInfo:
    info = inspect_video(path)
    if (
        info.width != width
        or info.height != height
        or abs(info.fps - fps) > 0.01
        or info.num_frames != num_frames
        or info.codec_name != "h264"
        or info.pixel_format != "yuv420p"
    ):
        raise ValueError(f"generated media contract mismatch: {path}: {info}")
    return info
