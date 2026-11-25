"""Deterministic scalar-map rendering and H.264 encoding."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .config import FPS, HEIGHT, NUM_FRAMES, WIDTH


def robust_bounds(field: np.ndarray) -> tuple[float, float]:
    low, high = (float(x) for x in np.percentile(field, (0.5, 99.5)))
    if not np.isfinite(low + high) or high <= low:
        low, high = float(field.min()), float(field.max())
    if high <= low:
        high = low + 1.0
    return low, high


def viewport_sequence(shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """Return a deterministic scan path shared by Input and Target."""
    height, width = shape
    crop_height = max(2, int(round(height * 0.72)))
    crop_width = max(2, int(round(width * 0.72)))
    margin_y = height - crop_height
    margin_x = width - crop_width
    path: list[tuple[int, int, int, int]] = []
    for frame_index in range(NUM_FRAMES):
        phase = frame_index / (NUM_FRAMES - 1)
        x = int(round(margin_x * phase))
        y = int(round(margin_y * (0.5 - 0.5 * np.cos(2.0 * np.pi * phase))))
        path.append((y, x, crop_height, crop_width))
    return path


def render_frame(
    field: np.ndarray,
    *,
    title: str,
    unit: str,
    bounds: tuple[float, float],
    viewport: tuple[int, int, int, int],
    frame_index: int,
) -> np.ndarray:
    low, high = bounds
    y, x, crop_height, crop_width = viewport
    crop = field[y:y + crop_height, x:x + crop_width]
    normalized = np.clip((crop - low) / (high - low), 0.0, 1.0)
    heatmap = cv2.applyColorMap(np.rint(normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heatmap = cv2.resize(heatmap, (540, 540), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((HEIGHT, WIDTH, 3), 18, dtype=np.uint8)
    canvas[62:602, 24:564] = heatmap
    cv2.putText(canvas, title, (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 2, cv2.LINE_AA)
    scan_label = f"spatial scan {frame_index + 1:02d}/{NUM_FRAMES} | viewport x={x}:{x + crop_width}, y={y}:{y + crop_height}"
    cv2.putText(canvas, scan_label, (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (210, 210, 210), 1, cv2.LINE_AA)
    gradient = np.arange(255, -1, -1, dtype=np.uint8).reshape(256, 1)
    bar = cv2.applyColorMap(cv2.resize(gradient, (26, 500)), cv2.COLORMAP_TURBO)
    canvas[82:582, 580:606] = bar
    for text, x, y in ((f"{high:.4g}", 566, 78), (f"{low:.4g}", 566, 604), (unit, 530, 626)):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def encode(frames: np.ndarray, output: Path) -> None:
    if frames.shape != (NUM_FRAMES, HEIGHT, WIDTH, 3):
        raise ValueError(f"unexpected frame tensor: {frames.shape}")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-threads", "1", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    result = subprocess.run(command, input=frames.tobytes(), capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))


def render_pair(current: np.ndarray, voltage: np.ndarray, input_path: Path, target_path: Path) -> dict[str, object]:
    if current.shape != voltage.shape:
        raise ValueError("Input and Target grids must be aligned before rendering")
    input_bounds = robust_bounds(current)
    target_bounds = robust_bounds(voltage)
    viewports = viewport_sequence(current.shape)
    input_frames = np.stack([
        render_frame(current, title="INPUT | chip current distribution", unit="current", bounds=input_bounds,
                     viewport=viewport, frame_index=index)
        for index, viewport in enumerate(viewports)
    ])
    target_frames = np.stack([
        render_frame(voltage, title="TARGET | regular-PDN IR-drop", unit="voltage drop", bounds=target_bounds,
                     viewport=viewport, frame_index=index)
        for index, viewport in enumerate(viewports)
    ])
    if np.array_equal(input_frames[0], input_frames[-1]) or np.array_equal(target_frames[0], target_frames[-1]):
        raise ValueError("spatial scan must contain visible frame variation")
    encode(input_frames, input_path)
    encode(target_frames, target_path)
    return {
        "input_color_bounds": [round(x, 12) for x in input_bounds],
        "target_color_bounds": [round(x, 12) for x in target_bounds],
        "colormap": "OpenCV TURBO; low=blue, high=red",
        "video_axis": "synchronized spatial viewport scan; not physical time",
        "viewport_fraction": 0.72,
        "viewport_path_yxhw": [list(value) for value in viewports],
    }
