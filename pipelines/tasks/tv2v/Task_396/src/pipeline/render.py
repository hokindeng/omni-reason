"""Deterministic multiview and polar-range rendering."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .config import AZIMUTH_BINS, ELEVATION_BINS, RANGE_MAX_M


def read_ply_xyz(path: Path) -> np.ndarray:
    payload = path.read_bytes()
    marker = b"end_header\n"
    offset = payload.find(marker)
    if offset < 0:
        raise ValueError(f"PLY header terminator missing: {path}")
    header = payload[: offset + len(marker)].decode("ascii")
    if "format binary_little_endian 1.0" not in header:
        raise ValueError("only binary little-endian PLY is accepted")
    if [line for line in header.splitlines() if line.startswith("property ")] != [
        "property float x", "property float y", "property float z"
    ]:
        raise ValueError("Task 396 requires exactly xyz float PLY points")
    count = int(next(line.split()[2] for line in header.splitlines() if line.startswith("element vertex ")))
    points = np.frombuffer(payload, dtype="<f4", offset=offset + len(marker)).reshape(-1, 3)
    if len(points) != count or not np.isfinite(points).all():
        raise ValueError("invalid PLY vertex payload")
    return points.astype(np.float64)


def rasterize(points: np.ndarray) -> np.ndarray:
    ranges = np.linalg.norm(points, axis=1)
    horizontal = np.hypot(points[:, 0], points[:, 1])
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    elevation = np.rad2deg(np.arctan2(-points[:, 2], horizontal))
    valid = np.isfinite(ranges) & (ranges > 0.0) & (ranges <= RANGE_MAX_M)
    valid &= elevation >= -16.5
    valid &= elevation < 15.5
    col = np.floor((azimuth + np.pi) * AZIMUTH_BINS / (2.0 * np.pi)).astype(np.int64)
    col %= AZIMUTH_BINS
    # Nearest integer-degree row center (-16..+15). This keeps the observed
    # odd-degree VLP-16 scan lines away from bin edges despite float32 xyz noise.
    row = np.floor(elevation + 16.5).astype(np.int64)
    valid &= (row >= 0) & (row < ELEVATION_BINS)
    raster = np.full((ELEVATION_BINS, AZIMUTH_BINS), np.nan, dtype=np.float32)
    flat = row[valid] * AZIMUTH_BINS + col[valid]
    order = np.argsort(ranges[valid], kind="stable")
    flat_sorted = flat[order]
    ranges_sorted = ranges[valid][order]
    unique, first = np.unique(flat_sorted, return_index=True)
    raster.reshape(-1)[unique] = ranges_sorted[first]
    return raster


def range_visualization(raster: np.ndarray) -> np.ndarray:
    valid = np.isfinite(raster)
    code = np.zeros(raster.shape, dtype=np.uint8)
    code[valid] = np.clip(np.rint(raster[valid] / RANGE_MAX_M * 254.0) + 1.0, 1, 255).astype(np.uint8)
    color = cv2.applyColorMap(code, cv2.COLORMAP_TURBO)
    color[~valid] = 0
    return np.repeat(color, 12, axis=0)


def multiview_frame(paths: list[Path]) -> np.ndarray:
    views = []
    for path in paths:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (640, 640):
            raise ValueError(f"invalid RGB frame {path}")
        views.append(cv2.resize(frame, (320, 320), interpolation=cv2.INTER_AREA))
    return np.vstack((np.hstack((views[0], views[1])), np.hstack((views[2], views[3]))))


def encode(frames: list[np.ndarray], output: Path, *, target: bool) -> None:
    with tempfile.TemporaryDirectory(prefix="task396-frames-") as name:
        root = Path(name)
        for index, frame in enumerate(frames):
            if not cv2.imwrite(str(root / f"{index:06d}.png"), frame):
                raise RuntimeError("PNG staging failed")
        pixel_format = "yuv444p" if target else "yuv420p"
        crf = "0"
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate", "10",
            "-i", str(root / "%06d.png"), "-frames:v", str(len(frames)), "-c:v", "libx264",
            "-preset", "medium", "-crf", crf, "-pix_fmt", pixel_format, "-threads", "1",
            "-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1",
            "-movflags", "+faststart", str(output),
        ]
        subprocess.run(command, check=True)
