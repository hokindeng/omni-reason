"""Quaternion, 3D box, camera transform, and clipping primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


@dataclass(frozen=True)
class ProjectedBox:
    segments: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    bounds: tuple[float, float, float, float]


def normalized_quaternion(values: np.ndarray | list[float]) -> np.ndarray:
    quaternion = np.asarray(values, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError("quaternion must be wxyz with shape (4,)")
    norm = float(np.linalg.norm(quaternion))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("quaternion must have a finite non-zero norm")
    return quaternion / norm


def slerp_wxyz(
    first: np.ndarray | list[float],
    second: np.ndarray | list[float],
    fraction: float,
) -> np.ndarray:
    """Shortest-path deterministic quaternion slerp in nuScenes wxyz order."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("slerp fraction must be in [0, 1]")
    q0 = normalized_quaternion(first)
    q1 = normalized_quaternion(second)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        return normalized_quaternion(q0 + fraction * (q1 - q0))
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    return (
        math.sin((1.0 - fraction) * theta) / sin_theta * q0
        + math.sin(fraction * theta) / sin_theta * q1
    )


def quaternion_matrix_wxyz(values: np.ndarray | list[float]) -> np.ndarray:
    w, x, y, z = normalized_quaternion(values)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def box_corners_global(
    translation: np.ndarray,
    size_wlh: np.ndarray,
    rotation_wxyz: np.ndarray,
) -> np.ndarray:
    """Return nuScenes-compatible corners as an 8x3 array."""
    width, length, height = np.asarray(size_wlh, dtype=np.float64)
    local = np.array(
        [
            [length / 2, width / 2, height / 2],
            [length / 2, -width / 2, height / 2],
            [-length / 2, -width / 2, height / 2],
            [-length / 2, width / 2, height / 2],
            [length / 2, width / 2, -height / 2],
            [length / 2, -width / 2, -height / 2],
            [-length / 2, -width / 2, -height / 2],
            [-length / 2, width / 2, -height / 2],
        ],
        dtype=np.float64,
    )
    rotation = quaternion_matrix_wxyz(rotation_wxyz)
    return local @ rotation.T + np.asarray(translation, dtype=np.float64)


def global_to_camera(
    points_global: np.ndarray,
    ego_translation: np.ndarray,
    ego_rotation_wxyz: np.ndarray,
    camera_translation: np.ndarray,
    camera_rotation_wxyz: np.ndarray,
) -> np.ndarray:
    """Apply the official nuScenes global->ego->sensor transform order."""
    points = np.asarray(points_global, dtype=np.float64)
    ego_rotation = quaternion_matrix_wxyz(ego_rotation_wxyz)
    camera_rotation = quaternion_matrix_wxyz(camera_rotation_wxyz)
    points_ego = (points - np.asarray(ego_translation, dtype=np.float64)) @ ego_rotation
    return (points_ego - np.asarray(camera_translation, dtype=np.float64)) @ camera_rotation


def _clip_near_plane(
    first: np.ndarray, second: np.ndarray, near_plane: float
) -> tuple[np.ndarray, np.ndarray] | None:
    first_inside = first[2] >= near_plane
    second_inside = second[2] >= near_plane
    if not first_inside and not second_inside:
        return None
    if first_inside and second_inside:
        return first, second
    fraction = (near_plane - first[2]) / (second[2] - first[2])
    clipped = first + fraction * (second - first)
    return (first, clipped) if first_inside else (clipped, second)


def _project(point: np.ndarray, intrinsic: np.ndarray) -> tuple[float, float]:
    projected = np.asarray(intrinsic, dtype=np.float64) @ point
    return float(projected[0] / projected[2]), float(projected[1] / projected[2])


def _clip_line_to_image(
    first: tuple[float, float],
    second: tuple[float, float],
    width: int,
    height: int,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Liang-Barsky line clipping using inclusive pixel bounds."""
    x0, y0 = first
    x1, y1 = second
    dx, dy = x1 - x0, y1 - y0
    p = (-dx, dx, -dy, dy)
    q = (x0, width - 1 - x0, y0, height - 1 - y0)
    lower, upper = 0.0, 1.0
    for denominator, numerator in zip(p, q):
        if abs(denominator) < 1e-12:
            if numerator < 0:
                return None
            continue
        ratio = numerator / denominator
        if denominator < 0:
            lower = max(lower, ratio)
        else:
            upper = min(upper, ratio)
        if lower > upper:
            return None
    return (
        (x0 + lower * dx, y0 + lower * dy),
        (x0 + upper * dx, y0 + upper * dy),
    )


def project_box(
    corners_camera: np.ndarray,
    intrinsic: np.ndarray,
    width: int,
    height: int,
    near_plane: float,
) -> ProjectedBox | None:
    segments = []
    points = []
    for first_index, second_index in BOX_EDGES:
        clipped_3d = _clip_near_plane(
            corners_camera[first_index], corners_camera[second_index], near_plane
        )
        if clipped_3d is None:
            continue
        first_2d = _project(clipped_3d[0], intrinsic)
        second_2d = _project(clipped_3d[1], intrinsic)
        clipped_2d = _clip_line_to_image(first_2d, second_2d, width, height)
        if clipped_2d is None:
            continue
        segments.append(clipped_2d)
        points.extend(clipped_2d)
    if not segments:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return ProjectedBox(
        segments=tuple(segments),
        bounds=(min(xs), min(ys), max(xs), max(ys)),
    )
