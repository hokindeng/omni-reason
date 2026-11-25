"""Deterministic fixed-scale Plate Carree rendering for Task 376."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np

from .config import (
    COASTLINE_SHA256,
    FPS,
    HEIGHT,
    INVALID_COLOR_BGR,
    MAP_HEIGHT,
    T2M_RANGE_CELSIUS,
    TOP_HEIGHT,
    WIDTH,
    Z500_RANGE_METERS,
)


def parse_coastlines(data: bytes) -> list[np.ndarray]:
    observed = hashlib.sha256(data).hexdigest()
    if observed != COASTLINE_SHA256:
        raise ValueError(f"coastline asset digest mismatch: {observed}")
    payload = json.loads(data)
    lines: list[np.ndarray] = []
    for feature in payload.get("features", []):
        geometry = feature.get("geometry") or {}
        kind = geometry.get("type")
        coordinates = geometry.get("coordinates") or []
        if kind == "LineString":
            candidates = [coordinates]
        elif kind == "MultiLineString":
            candidates = coordinates
        else:
            continue
        for values in candidates:
            line = np.asarray(values, dtype=np.float64)
            if line.ndim == 2 and line.shape[0] >= 2 and line.shape[1] >= 2:
                lines.append(line[:, :2])
    if not lines:
        raise ValueError("coastline asset has no line geometry")
    return lines


def _view(field: np.ndarray) -> np.ndarray:
    if field.shape != (240, 121):
        raise ValueError(f"unexpected longitude/latitude grid: {field.shape}")
    longitude = np.arange(0.0, 360.0, 1.5)
    wrapped = np.where(longitude >= 180.0, longitude - 360.0, longitude)
    order = np.argsort(wrapped)
    return np.ascontiguousarray(field[order, :].T[::-1, :])


def _colorize(field: np.ndarray, limits: tuple[float, float], colormap: int) -> np.ndarray:
    low, high = limits
    if not high > low:
        raise ValueError("renderer limits must be increasing")
    valid = np.isfinite(field)
    normalized = np.clip((field - low) / (high - low), 0.0, 1.0)
    indexed = np.rint(normalized * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(indexed, colormap)
    colored[~valid] = INVALID_COLOR_BGR
    return cv2.resize(colored, (WIDTH, MAP_HEIGHT), interpolation=cv2.INTER_CUBIC)


def _coastline_pixels(line: np.ndarray) -> np.ndarray:
    longitude = line[:, 0]
    latitude = line[:, 1]
    x = np.rint((longitude + 180.0) / 360.0 * (WIDTH - 1)).astype(np.int32)
    y = np.rint((90.0 - latitude) / 180.0 * (MAP_HEIGHT - 1)).astype(np.int32)
    return np.column_stack((x, y))


def _draw_coastlines(image: np.ndarray, coastlines: Iterable[np.ndarray]) -> None:
    for line in coastlines:
        pixels = _coastline_pixels(line)
        start = 0
        for index in range(1, len(pixels)):
            if abs(int(pixels[index, 0]) - int(pixels[index - 1, 0])) > WIDTH // 2:
                segment = pixels[start:index]
                if len(segment) >= 2:
                    cv2.polylines(image, [segment], False, (15, 15, 15), 2, cv2.LINE_AA)
                    cv2.polylines(image, [segment], False, (245, 245, 245), 1, cv2.LINE_AA)
                start = index
        segment = pixels[start:]
        if len(segment) >= 2:
            cv2.polylines(image, [segment], False, (15, 15, 15), 2, cv2.LINE_AA)
            cv2.polylines(image, [segment], False, (245, 245, 245), 1, cv2.LINE_AA)


def _text(
    canvas: np.ndarray,
    value: str,
    origin: tuple[int, int],
    *,
    scale: float,
    color: tuple[int, int, int] = (238, 238, 238),
    thickness: int = 1,
) -> None:
    cv2.putText(
        canvas,
        value,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _legend(
    canvas: np.ndarray,
    *,
    limits: tuple[float, float],
    colormap: int,
    label: str,
) -> None:
    y0 = TOP_HEIGHT + MAP_HEIGHT
    canvas[y0:, :] = (20, 20, 20)
    bar_x, bar_y, bar_width, bar_height = 180, y0 + 9, 600, 18
    gradient = np.arange(256, dtype=np.uint8).reshape(1, 256)
    colored = cv2.applyColorMap(gradient, colormap)
    colored = cv2.resize(colored, (bar_width, bar_height), interpolation=cv2.INTER_LINEAR)
    canvas[bar_y : bar_y + bar_height, bar_x : bar_x + bar_width] = colored
    cv2.rectangle(
        canvas,
        (bar_x, bar_y),
        (bar_x + bar_width - 1, bar_y + bar_height - 1),
        (230, 230, 230),
        1,
    )
    low, high = limits
    middle = (low + high) / 2.0
    _text(canvas, f"{low:.0f}", (bar_x - 6, y0 + 48), scale=0.42)
    _text(canvas, f"{middle:.0f}", (bar_x + bar_width // 2 - 20, y0 + 48), scale=0.42)
    _text(canvas, f"{high:.0f}", (bar_x + bar_width - 35, y0 + 48), scale=0.42)
    _text(canvas, label, (12, y0 + 26), scale=0.48)
    _text(canvas, "fixed corpus-wide physical scale", (790, y0 + 26), scale=0.38)


def render_frames(
    fields: np.ndarray,
    timestamps_utc: tuple[str, ...],
    coastlines: list[np.ndarray],
    *,
    role: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    value = np.asarray(fields, dtype=np.float32)
    if value.shape != (16, 240, 121):
        raise ValueError(f"unexpected field window shape: {value.shape}")
    if len(timestamps_utc) != 16:
        raise ValueError("renderer requires exactly 16 timestamps")
    if role == "input":
        limits = Z500_RANGE_METERS
        colormap = cv2.COLORMAP_VIRIDIS
        title = "INPUT | ERA5 geopotential height at 500 hPa"
        legend = "geopotential height (m)"
    elif role == "target":
        limits = T2M_RANGE_CELSIUS
        colormap = cv2.COLORMAP_TURBO
        title = "TARGET | ERA5 2 m air temperature"
        legend = "2 m air temperature (deg C)"
    else:
        raise ValueError(f"unknown renderer role: {role}")
    valid = value[np.isfinite(value)]
    if valid.size == 0:
        raise ValueError("renderer field has no finite values")
    frames: list[np.ndarray] = []
    for index, field in enumerate(value):
        canvas = np.full((HEIGHT, WIDTH, 3), 20, dtype=np.uint8)
        _text(canvas, title, (16, 24), scale=0.58)
        _text(canvas, timestamps_utc[index], (16, 48), scale=0.52)
        _text(canvas, f"step {index + 1:02d}/16 | 6-hour cadence", (670, 48), scale=0.48)
        map_image = _colorize(_view(field), limits, colormap)
        _draw_coastlines(map_image, coastlines)
        canvas[TOP_HEIGHT : TOP_HEIGHT + MAP_HEIGHT, :] = map_image
        _legend(canvas, limits=limits, colormap=colormap, label=legend)
        frames.append(canvas)
    low, high = limits
    stats = {
        "field_min": round(float(valid.min()), 6),
        "field_max": round(float(valid.max()), 6),
        "field_quantiles_p01_p50_p99": [
            round(float(item), 6) for item in np.quantile(valid, [0.01, 0.5, 0.99])
        ],
        "display_range": [low, high],
        "below_display_fraction": round(float(np.mean(valid < low)), 12),
        "above_display_fraction": round(float(np.mean(valid > high)), 12),
        "invalid_fraction": round(float(1.0 - valid.size / value.size), 12),
    }
    return np.ascontiguousarray(np.stack(frames), dtype=np.uint8), stats


def encode_bgr(frames: np.ndarray, output: Path) -> None:
    if frames.shape != (16, HEIGHT, WIDTH, 3) or frames.dtype != np.uint8:
        raise ValueError(f"unexpected rendered frame tensor: {frames.shape}/{frames.dtype}")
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
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-metadata",
        "creation_time=1970-01-01T00:00:00Z",
        str(output),
    ]
    result = subprocess.run(command, input=frames.tobytes(), capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))


def render_pair(
    z500_meters: np.ndarray,
    t2m_celsius: np.ndarray,
    timestamps_utc: tuple[str, ...],
    coastline_bytes: bytes,
    input_path: Path,
    target_path: Path,
) -> dict[str, Any]:
    if z500_meters.shape != t2m_celsius.shape:
        raise ValueError("Input and Target raw fields must have identical shapes")
    coastlines = parse_coastlines(coastline_bytes)
    input_frames, input_stats = render_frames(
        z500_meters, timestamps_utc, coastlines, role="input"
    )
    target_frames, target_stats = render_frames(
        t2m_celsius, timestamps_utc, coastlines, role="target"
    )
    encode_bgr(input_frames, input_path)
    encode_bgr(target_frames, target_path)
    return {
        "input_field_stats": input_stats,
        "target_field_stats": target_stats,
        "renderer_frame_digest_input": hashlib.sha256(input_frames.tobytes()).hexdigest(),
        "renderer_frame_digest_target": hashlib.sha256(target_frames.tobytes()).hexdigest(),
    }
