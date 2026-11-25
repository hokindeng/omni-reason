"""Deterministic Task 435 frame composition and encoding."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .config import CAMERA_LABELS, CAMERAS, PANEL_SIZE, SOURCE_VIEW_SIZE


def read_view(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"unreadable RGB frame: {path}")
    if frame.shape[:2] != (SOURCE_VIEW_SIZE, SOURCE_VIEW_SIZE):
        raise ValueError(f"unexpected frame geometry {frame.shape[:2]}: {path}")
    return frame


def missing_panel(camera: str) -> np.ndarray:
    panel = np.full((PANEL_SIZE, PANEL_SIZE, 3), 24, dtype=np.uint8)
    text = f"MISSING {CAMERA_LABELS[camera]} VIEW"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.68, 2
    (width, height), _ = cv2.getTextSize(text, font, scale, thickness)
    origin = ((PANEL_SIZE - width) // 2, (PANEL_SIZE + height) // 2)
    cv2.putText(panel, text, origin, font, scale, (235, 235, 235), thickness, cv2.LINE_AA)
    return panel


def composite_frame(paths: dict[str, Path], hidden_camera: str) -> np.ndarray:
    if set(paths) != set(CAMERAS):
        raise ValueError("four canonical camera paths are required")
    panels = {
        camera: missing_panel(camera)
        if camera == hidden_camera
        else cv2.resize(read_view(paths[camera]), (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_AREA)
        for camera in CAMERAS
    }
    return np.vstack(
        [
            np.hstack([panels["lcam_front"], panels["lcam_right"]]),
            np.hstack([panels["lcam_left"], panels["lcam_back"]]),
        ]
    )


def encode(frames: list[np.ndarray], destination: Path) -> None:
    if len(frames) != 40:
        raise ValueError("Task 435 videos require exactly 40 frames")
    height, width = frames[0].shape[:2]
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s:v", f"{width}x{height}", "-r", "10", "-i", "pipe:0", "-an", "-c:v",
        "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-threads", "1",
        "-movflags", "+faststart", str(destination),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            if frame.shape[:2] != (height, width):
                raise ValueError("frame geometry drift")
            assert process.stdin is not None
            process.stdin.write(frame.tobytes())
        assert process.stdin is not None
        process.stdin.close()
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed with status {return_code}: {destination}")
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"empty encoded video: {destination}")
