"""Deterministic velocity/vorticity slice rendering and H.264 encoding."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from .config import ARROW_GRID, FPS, GRID_SPACING, HEIGHT, PANEL_SIZE, WIDTH


def compute_vorticity(
    velocity: np.ndarray,
    *,
    spacing: tuple[float, float, float] = (
        GRID_SPACING,
        GRID_SPACING,
        GRID_SPACING,
    ),
) -> np.ndarray:
    """Return curl on the full T,Z,Y,X grid, including open boundaries."""
    value = np.asarray(velocity, dtype=np.float32)
    if value.ndim != 5 or value.shape[-1] != 3 or min(value.shape[1:4]) < 3:
        raise ValueError(f"unexpected velocity shape: {value.shape}")
    dz, dy, dx = spacing
    if min(dz, dy, dx) <= 0:
        raise ValueError("grid spacing must be positive")
    du_dz, du_dy, du_dx = np.gradient(
        value[..., 0], dz, dy, dx, axis=(1, 2, 3), edge_order=2
    )
    dv_dz, _dv_dy, dv_dx = np.gradient(
        value[..., 1], dz, dy, dx, axis=(1, 2, 3), edge_order=2
    )
    _dw_dz, dw_dy, dw_dx = np.gradient(
        value[..., 2], dz, dy, dx, axis=(1, 2, 3), edge_order=2
    )
    curl = np.stack((dw_dy - dv_dz, du_dz - dw_dx, dv_dx - du_dy), axis=-1)
    return np.ascontiguousarray(curl, dtype=np.float32)


def robust_scale(vectors: np.ndarray) -> float:
    magnitudes = np.linalg.norm(vectors, axis=-1)
    scale = float(np.percentile(magnitudes, 99.0))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = max(float(magnitudes.max(initial=0.0)), 1.0)
    return scale


def _plane(vector: np.ndarray, plane: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return magnitude and in-plane horizontal/vertical vector components."""
    center = vector.shape[0] // 2
    if plane == "XY":
        selected = vector[center, :, :, :]
        return np.linalg.norm(selected, axis=-1), selected[..., 0], selected[..., 1]
    if plane == "XZ":
        selected = vector[:, center, :, :]
        return np.linalg.norm(selected, axis=-1), selected[..., 0], selected[..., 2]
    if plane == "YZ":
        selected = vector[:, :, center, :]
        return np.linalg.norm(selected, axis=-1), selected[..., 1], selected[..., 2]
    raise ValueError(f"unknown plane: {plane}")


def _draw_panel(vector: np.ndarray, plane: str, scale: float) -> np.ndarray:
    magnitude, horizontal, vertical = _plane(vector, plane)
    normalized = np.clip(magnitude / scale, 0.0, 1.0)
    color = cv2.applyColorMap(np.rint(normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    panel = cv2.resize(color, (PANEL_SIZE, PANEL_SIZE), interpolation=cv2.INTER_CUBIC)
    indices_y = np.linspace(1, magnitude.shape[0] - 2, ARROW_GRID).round().astype(int)
    indices_x = np.linspace(1, magnitude.shape[1] - 2, ARROW_GRID).round().astype(int)
    cell_x = PANEL_SIZE / magnitude.shape[1]
    cell_y = PANEL_SIZE / magnitude.shape[0]
    max_length = min(cell_x, cell_y) * 0.75
    for iy in indices_y:
        for ix in indices_x:
            dx = float(horizontal[iy, ix])
            dy = float(vertical[iy, ix])
            norm = float(np.hypot(dx, dy))
            if norm <= 1e-12:
                continue
            length = max_length * min(norm / scale, 1.0)
            cx = int(round((ix + 0.5) * cell_x))
            cy = int(round((iy + 0.5) * cell_y))
            ex = int(round(cx + length * dx / norm))
            ey = int(round(cy - length * dy / norm))
            cv2.arrowedLine(
                panel,
                (cx, cy),
                (ex, ey),
                (20, 20, 20),
                3,
                cv2.LINE_AA,
                tipLength=0.35,
            )
            cv2.arrowedLine(
                panel,
                (cx, cy),
                (ex, ey),
                (245, 245, 245),
                1,
                cv2.LINE_AA,
                tipLength=0.35,
            )
    cv2.rectangle(panel, (0, 0), (PANEL_SIZE - 1, PANEL_SIZE - 1), (230, 230, 230), 1)
    cv2.putText(panel, plane, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 10), 3, cv2.LINE_AA)
    cv2.putText(
        panel,
        plane,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (250, 250, 250),
        1,
        cv2.LINE_AA,
    )
    return panel


def render_frames(
    vectors: np.ndarray,
    *,
    scale: float,
    title: str,
    field_label: str,
    direction_label: str,
    time_start: int,
) -> np.ndarray:
    if vectors.ndim != 5 or vectors.shape[-1] != 3:
        raise ValueError(f"unexpected vector field shape: {vectors.shape}")
    frames: list[np.ndarray] = []
    for frame_index, vector in enumerate(vectors):
        canvas = np.full((HEIGHT, WIDTH, 3), 19, dtype=np.uint8)
        cv2.putText(
            canvas,
            title,
            (24, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (242, 242, 242),
            1,
            cv2.LINE_AA,
        )
        positions = {"XY": (24, 28), "XZ": (268, 28), "YZ": (24, 276)}
        for plane, (x, y) in positions.items():
            canvas[y : y + PANEL_SIZE, x : x + PANEL_SIZE] = _draw_panel(vector, plane, scale)
        legend_x, legend_y = 268, 292
        gradient = np.arange(256, dtype=np.uint8).reshape(256, 1)
        gradient = cv2.resize(gradient, (32, 158), interpolation=cv2.INTER_LINEAR)
        bar = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
        canvas[legend_y : legend_y + 158, legend_x : legend_x + 32] = bar
        labels = (
            (f"color: {field_label}", legend_y + 14, 0.39),
            ("range: 0 to p99", legend_y + 34, 0.39),
            (f"p99 {scale:.4g}", legend_y + 53, 0.40),
            (f"arrows: {direction_label}", legend_y + 78, 0.36),
            (f"time index {time_start + frame_index}", legend_y + 108, 0.40),
            (f"frame {frame_index + 1}/{len(vectors)}", legend_y + 130, 0.40),
        )
        for label, y, font_scale in labels:
            cv2.putText(
                canvas,
                label,
                (310, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (225, 225, 225),
                1,
                cv2.LINE_AA,
            )
        frames.append(canvas)
    return np.ascontiguousarray(np.stack(frames), dtype=np.uint8)


def encode_bgr(frames: np.ndarray, output: Path) -> None:
    if frames.ndim != 4 or frames.shape[1:] != (HEIGHT, WIDTH, 3):
        raise ValueError(f"unexpected rendered video shape: {frames.shape}")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "slow",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    result = subprocess.run(command, input=frames.tobytes(), capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))


def render_pair(
    velocity: np.ndarray,
    vorticity: np.ndarray,
    input_path: Path,
    target_path: Path,
    *,
    time_start: int,
) -> dict[str, Any]:
    if velocity.shape != vorticity.shape:
        raise ValueError("velocity and vorticity fields must have identical shapes")
    velocity_scale = robust_scale(velocity)
    vorticity_scale = robust_scale(vorticity)
    encode_bgr(
        render_frames(
            velocity,
            scale=velocity_scale,
            title="VELOCITY FIELD | speed + direction",
            field_label="speed magnitude",
            direction_label="velocity direction",
            time_start=time_start,
        ),
        input_path,
    )
    encode_bgr(
        render_frames(
            vorticity,
            scale=vorticity_scale,
            title="VORTICITY FIELD | magnitude + rotation direction",
            field_label="vorticity magnitude",
            direction_label="rotation direction",
            time_start=time_start,
        ),
        target_path,
    )
    return {
        "velocity_magnitude_p99": round(velocity_scale, 9),
        "vorticity_magnitude_p99": round(vorticity_scale, 9),
        "vorticity_formula": (
            "omega=curl(u), second-order central interior and "
            "second-order one-sided open-boundary differences"
        ),
        "grid_spacing_xyz": [round(GRID_SPACING, 12)] * 3,
    }
