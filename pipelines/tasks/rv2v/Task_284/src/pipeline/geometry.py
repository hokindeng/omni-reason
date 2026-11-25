"""Measured DROID end-effector pose projection and paper-style rendering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from . import config


@dataclass(frozen=True)
class ProjectionResult:
    pixels_xy: np.ndarray
    depth_m: np.ndarray
    finite: np.ndarray


def pose_xyz_euler_matrix(pose_xyz_euler: np.ndarray) -> np.ndarray:
    """Convert DROID XYZ metres plus XYZ Euler radians to a 4x4 matrix."""
    pose = np.asarray(pose_xyz_euler, dtype=np.float64)
    if pose.shape != (6,) or not np.all(np.isfinite(pose)):
        raise ValueError("DROID pose must be a finite shape-(6,) XYZ+Euler row")
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = Rotation.from_euler("xyz", pose[3:]).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix


def eef_axis_points_base(
    pose_xyz_euler: np.ndarray,
    *,
    axis_length_m: float = config.AXIS_LENGTH_M,
) -> np.ndarray:
    """Return origin and positive local X/Y/Z endpoints in the robot base frame."""
    if not np.isfinite(axis_length_m) or axis_length_m <= 0:
        raise ValueError("axis_length_m must be positive and finite")
    transform = pose_xyz_euler_matrix(pose_xyz_euler)
    local = np.asarray(
        [
            [0.0, 0.0, 0.0, 1.0],
            [axis_length_m, 0.0, 0.0, 1.0],
            [0.0, axis_length_m, 0.0, 1.0],
            [0.0, 0.0, axis_length_m, 1.0],
        ],
        dtype=np.float64,
    )
    return (transform @ local.T).T[:, :3]


def project_base_points(
    points_base_m: np.ndarray,
    camera_to_base_xyz_euler: np.ndarray,
    intrinsic_matrix: np.ndarray,
) -> ProjectionResult:
    """Project base-frame points using DROID's camera-to-base convention."""
    points = np.asarray(points_base_m, dtype=np.float64)
    intrinsics = np.asarray(intrinsic_matrix, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_base_m must have shape (N, 3)")
    if intrinsics.shape != (3, 3) or not np.all(np.isfinite(intrinsics)):
        raise ValueError("intrinsic_matrix must be a finite shape-(3, 3) matrix")
    if intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
        raise ValueError("camera focal lengths must be positive")

    camera_to_base = pose_xyz_euler_matrix(camera_to_base_xyz_euler)
    base_to_camera = np.linalg.inv(camera_to_base)
    homogeneous = np.concatenate(
        (points, np.ones((len(points), 1), dtype=np.float64)), axis=1
    )
    camera = (base_to_camera @ homogeneous.T).T[:, :3]
    depth = camera[:, 2]
    finite = np.all(np.isfinite(camera), axis=1) & (depth > 1e-6)
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    projected = (intrinsics @ camera[finite].T).T
    pixels[finite] = projected[:, :2] / projected[:, 2:3]
    return ProjectionResult(pixels, depth, finite)


def _inside(point: np.ndarray, width: int, height: int) -> bool:
    return bool(0 <= point[0] < width and 0 <= point[1] < height)


def _clip_segment(
    start: np.ndarray,
    end: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Liang-Barsky clip against the closed pixel rectangle."""
    delta = end - start
    lower, upper = 0.0, 1.0
    for p, q in (
        (-delta[0], start[0]),
        (delta[0], width - 1 - start[0]),
        (-delta[1], start[1]),
        (delta[1], height - 1 - start[1]),
    ):
        if abs(float(p)) < 1e-12:
            if q < 0:
                return None
            continue
        ratio = float(q / p)
        if p < 0:
            lower = max(lower, ratio)
        else:
            upper = min(upper, ratio)
        if lower > upper:
            return None
    return start + lower * delta, start + upper * delta


def _visible_segments(
    projection: ProjectionResult,
    *,
    width: int,
    height: int,
) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]]:
    if len(projection.pixels_xy) != 4:
        raise ValueError("Task 284 requires one EEF origin and three axis endpoints")
    if min(width, height) <= 0:
        raise ValueError("render geometry must be positive")
    if not projection.finite[0]:
        return []
    origin = projection.pixels_xy[0]
    segments = []
    for endpoint_index, colour in enumerate(config.AXIS_RGB, start=1):
        if not projection.finite[endpoint_index]:
            continue
        clipped = _clip_segment(
            origin, projection.pixels_xy[endpoint_index], width, height
        )
        if clipped is not None:
            segments.append((*clipped, colour))
    return segments


def eef_visibility_facts(
    projection: ProjectionResult,
    *,
    width: int,
    height: int,
) -> dict[str, float | int]:
    """Measure clipped axes without allocating a full raster frame."""
    segments = _visible_segments(projection, width=width, height=height)
    lengths = [float(np.linalg.norm(end - start)) for start, end, _ in segments]
    return {
        "visible_axes": len(segments),
        "minimum_projected_axis_length_px": round(min(lengths, default=0.0), 6),
        "mean_projected_axis_length_px": round(
            float(np.mean(lengths)) if lengths else 0.0, 6
        ),
    }


def render_eef_frame(
    projection: ProjectionResult,
    *,
    width: int,
    height: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Render one white-background RGB coordinate frame and visibility facts."""
    scale = max(1.0, height / 720.0)
    line_width = max(1, round(config.LINE_WIDTH_AT_720P * scale))
    origin_radius = max(1, round(config.ORIGIN_RADIUS_AT_720P * scale))
    image = Image.new("RGB", (width, height), config.BACKGROUND_RGB)
    draw = ImageDraw.Draw(image)
    segments = _visible_segments(projection, width=width, height=height)

    if projection.finite[0]:
        origin = projection.pixels_xy[0]
        for clipped_start, clipped_end, colour in segments:
            draw.line(
                (tuple(clipped_start), tuple(clipped_end)),
                fill=colour,
                width=line_width,
            )
        if _inside(origin, width, height):
            x, y = (float(value) for value in origin)
            draw.ellipse(
                (x - origin_radius, y - origin_radius, x + origin_radius, y + origin_radius),
                fill=config.ORIGIN_RGB,
            )

    return np.asarray(image), eef_visibility_facts(
        projection, width=width, height=height
    )


def overlay_eef_on_rgb(
    rgb: np.ndarray,
    projection: ProjectionResult,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Build the paper-style EEF frame, then composite its sparse marks on RGB."""
    frame = np.asarray(rgb)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 HxWx3 array")
    height, width = frame.shape[:2]
    eef_frame, facts = render_eef_frame(projection, width=width, height=height)
    background = np.asarray(config.BACKGROUND_RGB, dtype=np.uint8)
    marks = np.any(eef_frame != background, axis=2)
    composited = frame.copy()
    composited[marks] = eef_frame[marks]
    return composited, facts
