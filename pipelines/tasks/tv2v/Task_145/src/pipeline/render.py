"""Deterministic Task_145 frame rendering and H.264 encoding."""

from __future__ import annotations

import colorsys
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg

from .config import FPS, PALETTE_RGB


def instance_color_rgb(index: int) -> tuple[int, int, int]:
    if index < len(PALETTE_RGB):
        return PALETTE_RGB[index]
    # Golden-ratio hue spacing provides deterministic extension without palette cycling.
    hue = ((index - len(PALETTE_RGB) + 1) * 0.6180339887498949) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.82, 0.96)
    return round(red * 255), round(green * 255), round(blue * 255)


def encode(frames: list[Path], destination: Path, fps: int = FPS) -> dict[str, int | float]:
    if not frames:
        raise ValueError("cannot encode an empty frame sequence")
    first = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"unreadable frame: {frames[0]}")
    height, width = first.shape[:2]
    temporary = destination.with_suffix(".avi")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer: {temporary}")
    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (height, width):
                raise ValueError(f"invalid or inconsistent frame: {frame_path}")
            writer.write(frame)
    finally:
        writer.release()
    try:
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-i", str(temporary), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(destination),
            ],
            check=True,
        )
    finally:
        temporary.unlink(missing_ok=True)
    return {"width": width, "height": height, "fps": fps, "num_frames": len(frames)}
