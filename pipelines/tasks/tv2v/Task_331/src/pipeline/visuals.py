"""Frozen Task_331 palette, camera framing, and visibility helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


ROLE_COLORS_HEX = {
    "neutral": "#F2F2F2",
    "tool": "#E69F00",
    "target": "#56B4E9",
    "ground": "#2B2B2B",
}
ROLE_COLORS_RGB = {
    role: tuple(int(color[index : index + 2], 16) / 255.0 for index in (1, 3, 5))
    for role, color in ROLE_COLORS_HEX.items()
}

CAMERA_VECTOR = (-1.0, 1.0, 0.70)
CAMERA_DISTANCE_FACTOR = 1.40
CAMERA_PADDING_M = 0.18
CAMERA_MIN_DISTANCE_M = 0.55

# Decoded target frames must show each semantic role at a useful scale in at
# least this fraction of the clip. These values are deliberately conservative
# until a larger Gate B pilot calibrates them against the real renderer.
MIN_ROLE_PIXELS = 500
MIN_VISIBLE_FRAME_FRACTION = 0.80


def normalized(values: Sequence[float], *, label: str) -> np.ndarray:
    """Return a finite unit vector or fail closed."""

    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{label} must be a finite XYZ vector")
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError(f"{label} must be non-zero")
    return vector / norm


def fixed_camera(points: np.ndarray) -> dict[str, object]:
    """Frame a full-clip hand/tool/target point union with one fixed camera."""

    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError("camera points must be a finite Nx3 array")
    if len(values) < 4:
        raise ValueError("camera framing requires at least four points")
    lo = values.min(axis=0)
    hi = values.max(axis=0)
    center = 0.5 * (lo + hi)
    extent = max(float(np.linalg.norm(hi - lo)), 0.20)
    distance = max(
        CAMERA_MIN_DISTANCE_M,
        CAMERA_DISTANCE_FACTOR * extent + CAMERA_PADDING_M,
    )
    vector = normalized(CAMERA_VECTOR, label="camera vector")
    eye = center + distance * vector
    return {
        "eye": eye,
        "lookat": center,
        "distance_m": distance,
        "extent_m": extent,
        "bounds_min": lo,
        "bounds_max": hi,
    }


def semantic_pixel_counts(frame_rgb: np.ndarray) -> dict[str, int]:
    """Count robust orange/blue pixels in decoded fixed-palette output."""

    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must have at least three channels")
    rgb = frame[:, :, :3].astype(np.int16)
    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]
    tool = (red >= 70) & (red >= green + 18) & (green >= blue + 25) & (red >= 2 * blue)
    target = (
        (blue >= 70) & (blue >= red + 20) & (green >= red + 10) & (blue >= green + 8)
    )
    return {"tool": int(tool.sum()), "target": int(target.sum())}


def visibility_summary(counts: list[int]) -> dict[str, float | int]:
    """Summarize one role's per-frame semantic pixel coverage."""

    if not counts or any(not isinstance(value, int) or value < 0 for value in counts):
        raise ValueError("visibility counts must be non-negative integers")
    values = np.asarray(counts, dtype=np.int64)
    visible = values >= MIN_ROLE_PIXELS
    return {
        "minimum_pixels": int(values.min()),
        "median_pixels": int(np.median(values)),
        "maximum_pixels": int(values.max()),
        "visible_frame_count": int(visible.sum()),
        "visible_frame_fraction": float(visible.mean()),
    }
