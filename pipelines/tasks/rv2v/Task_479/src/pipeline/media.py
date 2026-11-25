from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .config import EYES_END, FPS, FRAME_COUNT, HEIGHT, LIPS_END, SOURCE_HOLD_END, WIDTH


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rgb(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"cannot decode image: {path}")
    if frame.shape[:2] != (HEIGHT, WIDTH):
        raise ValueError(f"image must be {WIDTH}x{HEIGHT}: {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def _soft_ellipse(cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    distance = ((xx / WIDTH - cx) / rx) ** 2 + ((yy / HEIGHT - cy) / ry) ** 2
    mask = np.clip((1.15 - distance) / 0.30, 0.0, 1.0).astype(np.float32)
    return cv2.GaussianBlur(mask, (0, 0), 3.0)


def progressive_frames(source: np.ndarray, transfer: np.ndarray):
    eye = np.maximum(
        _soft_ellipse(0.34, 0.40, 0.18, 0.105),
        _soft_ellipse(0.66, 0.40, 0.18, 0.105),
    )
    lip = _soft_ellipse(0.50, 0.69, 0.20, 0.09)
    xx = np.arange(WIDTH, dtype=np.float32)[None, :]
    for index in range(FRAME_COUNT):
        eye_weight = _smoothstep((index - SOURCE_HOLD_END) / (EYES_END - SOURCE_HOLD_END))
        lip_weight = _smoothstep((index - EYES_END) / (LIPS_END - EYES_END))
        wipe_progress = _smoothstep((index - LIPS_END) / (FRAME_COUNT - 1 - LIPS_END))
        wipe_edge = wipe_progress * (WIDTH + 48.0) - 24.0
        wipe = np.clip((wipe_edge - xx + 24.0) / 48.0, 0.0, 1.0)
        alpha = np.maximum(np.maximum(eye * eye_weight, lip * lip_weight), wipe)
        alpha = alpha[..., None]
        yield np.clip(source * (1.0 - alpha) + transfer * alpha, 0, 255).astype(np.uint8)


def encode_video(path: Path, frames) -> None:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-threads", "1", "-frames:v", str(FRAME_COUNT), str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    count = 0
    try:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
            count += 1
        process.stdin.close()
        status = process.wait()
    except Exception:
        process.kill()
        raise
    if status or count != FRAME_COUNT or not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"video encode failed: {path}, frames={count}, status={status}")
