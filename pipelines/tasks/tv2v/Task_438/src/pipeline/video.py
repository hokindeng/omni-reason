"""Deterministic H.264 encoding and independent media probing."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from .config import FPS, FRAME_COUNT, OUTPUT_HEIGHT, OUTPUT_WIDTH


def encode_video(frames: Iterable[Image.Image], output: Path) -> None:
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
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
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-y",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    count = 0
    try:
        for frame in frames:
            if frame.size != (OUTPUT_WIDTH, OUTPUT_HEIGHT):
                raise ValueError("frame geometry differs from frozen output geometry")
            process.stdin.write(
                np.asarray(frame.convert("RGB"), dtype=np.uint8).tobytes()
            )
            count += 1
        process.stdin.close()
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(f"ffmpeg exited with status {return_code}")
    if count != FRAME_COUNT:
        raise ValueError(f"expected {FRAME_COUNT} frames, received {count}")


def probe_video(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if image is None or image.size == 0:
            raise ValueError(f"empty decoded frame in {path}")
        frames += 1
    capture.release()
    return {"width": width, "height": height, "fps": fps, "num_frames": frames}
