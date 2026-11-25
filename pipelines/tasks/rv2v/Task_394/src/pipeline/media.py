from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import cv2
import imageio_ffmpeg
import numpy as np

from .config import FPS, HEIGHT, MAX_DISPARITY_SOURCE_PIXELS, WIDTH


def sha256_file(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def file_identity(path: Path) -> dict[str, object]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def load_rgb(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"unreadable RGB frame: {path}")
    resized = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def colorize_disparity(path: Path) -> tuple[np.ndarray, dict[str, float]]:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.dtype != np.uint16 or raw.ndim != 2:
        raise ValueError(f"expected uint16 disparity PNG: {path}")
    valid = raw != 0
    disparity = raw.astype(np.float32) / 256.0
    normalized = np.clip(
        disparity / MAX_DISPARITY_SOURCE_PIXELS,
        0.0,
        1.0,
    )
    colored_bgr = cv2.applyColorMap(
        (normalized * 255.0).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    colored_bgr[~valid] = 0
    resized = cv2.resize(
        colored_bgr,
        (WIDTH, HEIGHT),
        interpolation=cv2.INTER_NEAREST,
    )
    statistics = {
        "valid_fraction": float(np.count_nonzero(valid) / valid.size),
        "maximum_source_pixels": float(disparity[valid].max()) if valid.any() else 0.0,
        "mean_source_pixels": float(disparity[valid].mean()) if valid.any() else 0.0,
    }
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), statistics


def encode_video(path: Path, frames: Iterable[np.ndarray]) -> int:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite video: {path}")
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        ffmpeg_log_level="error",
        output_params=[
            "-crf",
            "18",
            "-preset",
            "medium",
            "-threads",
            "1",
            "-fflags",
            "+bitexact",
            "-flags:v",
            "+bitexact",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    count = 0
    try:
        for frame in frames:
            if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
                raise ValueError("video frame shape/dtype mismatch")
            writer.send(np.ascontiguousarray(frame))
            count += 1
    finally:
        writer.close()
    if count <= 0 or not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f"empty encoded video: {path}")
    return count


def probe_video(path: Path) -> dict[str, object]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    expected = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    decoded = 0
    while True:
        ok, _frame = capture.read()
        if not ok:
            break
        decoded += 1
    capture.release()
    if (width, height) != (WIDTH, HEIGHT):
        raise ValueError(f"video resolution mismatch: {path}")
    if abs(fps - FPS) > 0.01:
        raise ValueError(f"video FPS mismatch: {path}")
    if decoded != expected or decoded <= 0:
        raise ValueError(f"video decode count mismatch: {path}")
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": decoded,
    }
