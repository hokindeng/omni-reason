from __future__ import annotations

import re
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np


def _decode(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None or frame.ndim != 3:
        raise ValueError(f"unreadable frame: {path}")
    return frame


def encode(frames: tuple[Path, ...], output: Path, fps: float) -> tuple[int, int]:
    first = _decode(frames[0])
    height, width = first.shape[:2]
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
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
        "-movflags",
        "+faststart",
        str(output),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for path in frames:
            frame = _decode(path)
            if frame.shape[:2] != (height, width):
                raise ValueError(f"frame geometry drift: {path}")
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        stderr = (
            process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
        )
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {stderr[-2000:]}")
    except Exception:
        process.kill()
        raise
    return width, height


def probe(path: Path) -> dict[str, int | float | str]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[:2] != (height, width):
            raise ValueError(f"decoded geometry drift: {path}")
        frame_count += 1
    capture.release()
    inspected = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if inspected.returncode != 0 or not re.search(
        r"Video:\s+h264(?:\s|,)", inspected.stderr
    ):
        raise ValueError(f"video is not fully decodable H.264: {path}")
    return {
        "codec": "h264",
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": frame_count,
    }
