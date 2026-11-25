"""Deterministic browser-compatible media for privacy-reduced Validation review."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np


RGB_REDACTED_WIDTH = 160
RGB_REDACTED_HEIGHT = 120


def make_validation_proxy(
    source: Path,
    destination: Path,
    *,
    redact_rgb: bool,
) -> None:
    """Transcode one Validation stream to H.264 and redact fine RGB detail."""
    capture = cv2.VideoCapture(str(source))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if min(width, height, fps, frame_count) <= 0:
        capture.release()
        raise ValueError(f"unreadable Validation video: {source}")
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-fflags",
        "+bitexact",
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
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-flags:v",
        "+bitexact",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    if process.stdin is None:
        capture.release()
        raise RuntimeError("cannot open Validation proxy encoder")
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if redact_rgb:
                softened = cv2.GaussianBlur(frame, (13, 13), 0)
                reduced = cv2.resize(
                    softened,
                    (RGB_REDACTED_WIDTH, RGB_REDACTED_HEIGHT),
                    interpolation=cv2.INTER_AREA,
                )
                frame = cv2.resize(
                    reduced,
                    (width, height),
                    interpolation=cv2.INTER_CUBIC,
                )
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
            count += 1
    finally:
        capture.release()
        process.stdin.close()
    if process.wait() != 0 or count != frame_count:
        raise RuntimeError(
            f"Validation proxy encoding failed or changed frame count: {source}"
        )
