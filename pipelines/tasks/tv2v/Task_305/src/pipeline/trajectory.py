"""GT camera-pose projection and fixed mini-map viewport math."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import DEFAULT_CONFIG, PipelineConfig


def _rounded(value: float) -> float:
    rounded = round(float(value), 12)
    return 0.0 if rounded == -0.0 else rounded


def _vector_record(value: np.ndarray) -> list[float]:
    return [_rounded(item) for item in value.tolist()]


def validate_camera_to_world(
    matrix: np.ndarray,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    pose = np.asarray(matrix, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError("every transform_matrix must be 4x4")
    if not np.isfinite(pose).all():
        raise ValueError("camera pose contains a non-finite value")
    if not np.allclose(pose[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-8):
        raise ValueError("camera pose has an invalid homogeneous last row")
    rotation = pose[:3, :3]
    gram = rotation.T @ rotation
    if not np.allclose(
        gram,
        np.eye(3),
        atol=config.rotation_tolerance,
        rtol=0.0,
    ):
        raise ValueError("camera pose rotation is not orthonormal")
    determinant = float(np.linalg.det(rotation))
    if (
        not math.isfinite(determinant)
        or abs(determinant - 1.0) > config.rotation_tolerance
    ):
        raise ValueError("camera pose rotation determinant is not +1")
    return pose


def _horizontal_camera_right(rotation: np.ndarray, up: np.ndarray) -> np.ndarray:
    camera_right = rotation[:, 0]
    projected = camera_right - up * float(np.dot(camera_right, up))
    norm = float(np.linalg.norm(projected))
    if norm < 1e-8:
        optical_forward = -rotation[:, 2]
        forward_projected = optical_forward - up * float(np.dot(optical_forward, up))
        forward_norm = float(np.linalg.norm(forward_projected))
        if forward_norm < 1e-8:
            raise ValueError("camera yaw is undefined on the world ground plane")
        forward_projected /= forward_norm
        projected = np.cross(forward_projected, up)
        norm = float(np.linalg.norm(projected))
    return projected / norm


@dataclass(frozen=True)
class MapTrajectory:
    positions: np.ndarray
    headings: np.ndarray
    origin_world: np.ndarray
    right_world: np.ndarray
    forward_world: np.ndarray
    world_up: np.ndarray
    planar_path_length: float
    planar_span: float

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "pose_type": "camera_to_world",
            "pose_format": "Nerfstudio transforms.json",
            "camera_convention": (
                "OpenGL/Blender: +X right, +Y up, -Z optical forward"
            ),
            "world_convention": "+Z up; XY ground plane",
            "map_origin_world": _vector_record(self.origin_world),
            "map_right_world": _vector_record(self.right_world),
            "map_forward_world": _vector_record(self.forward_world),
            "world_up": _vector_record(self.world_up),
            "map_positions": [_vector_record(row) for row in self.positions],
            "map_headings": [_vector_record(row) for row in self.headings],
            "planar_path_length_source_units": _rounded(self.planar_path_length),
            "planar_span_source_units": _rounded(self.planar_span),
        }


def project_camera_trajectory(
    matrices: Sequence[np.ndarray],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> MapTrajectory:
    if not matrices:
        raise ValueError("camera trajectory is empty")
    poses = [validate_camera_to_world(matrix, config=config) for matrix in matrices]
    up = np.asarray(config.world_up, dtype=np.float64)
    up /= np.linalg.norm(up)
    first = poses[0]
    right = _horizontal_camera_right(first[:3, :3], up)
    forward = np.cross(up, right)
    forward /= np.linalg.norm(forward)
    origin = first[:3, 3].copy()

    positions: list[list[float]] = []
    headings: list[list[float]] = []
    for pose in poses:
        delta = pose[:3, 3] - origin
        positions.append([float(np.dot(delta, right)), float(np.dot(delta, forward))])
        current_right = _horizontal_camera_right(pose[:3, :3], up)
        current_forward = np.cross(up, current_right)
        current_forward /= np.linalg.norm(current_forward)
        heading = np.asarray(
            [
                float(np.dot(current_forward, right)),
                float(np.dot(current_forward, forward)),
            ],
            dtype=np.float64,
        )
        heading_norm = float(np.linalg.norm(heading))
        if heading_norm < 1e-8:
            raise ValueError("camera heading projection is degenerate")
        headings.append((heading / heading_norm).tolist())

    position_array = np.asarray(positions, dtype=np.float64)
    heading_array = np.asarray(headings, dtype=np.float64)
    if len(position_array) > 1:
        steps = np.diff(position_array, axis=0)
        path_length = float(np.linalg.norm(steps, axis=1).sum())
    else:
        path_length = 0.0
    span = float(np.ptp(position_array, axis=0).max())
    if not math.isfinite(path_length) or not math.isfinite(span):
        raise ValueError("projected camera trajectory is non-finite")
    return MapTrajectory(
        positions=position_array,
        headings=heading_array,
        origin_world=origin,
        right_world=right,
        forward_world=forward,
        world_up=up,
        planar_path_length=path_length,
        planar_span=span,
    )


def select_best_window_start(
    matrices: Sequence[np.ndarray],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> int:
    if len(matrices) < config.frames_per_sample:
        raise ValueError(
            f"scene has {len(matrices)} poses; at least {config.frames_per_sample} required"
        )
    eligible: list[tuple[float, int]] = []
    last_start = len(matrices) - config.frames_per_sample
    for start in range(0, last_start + 1, config.window_stride):
        window = matrices[start : start + config.frames_per_sample]
        try:
            trajectory = project_camera_trajectory(window, config=config)
        except ValueError:
            continue
        if trajectory.planar_span < config.minimum_planar_span:
            continue
        eligible.append((trajectory.planar_path_length, start))
    if not eligible:
        raise ValueError("scene has no non-degenerate full Task 305 window")
    eligible.sort(key=lambda item: (-item[0], item[1]))
    return eligible[0][1]


@dataclass(frozen=True)
class MapViewport:
    center_map: np.ndarray
    pixels_per_source_unit: float
    panel_size: int
    path_padding: int

    def map_to_panel_pixels(self, positions: np.ndarray) -> np.ndarray:
        points = np.asarray(positions, dtype=np.float64)
        centered = points - self.center_map
        pixels = np.empty_like(centered)
        pixels[:, 0] = (
            self.panel_size / 2.0 + centered[:, 0] * self.pixels_per_source_unit
        )
        pixels[:, 1] = (
            self.panel_size / 2.0 - centered[:, 1] * self.pixels_per_source_unit
        )
        return pixels

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "panel_size_pixels": self.panel_size,
            "path_padding_pixels": self.path_padding,
            "center_map": _vector_record(self.center_map),
            "pixels_per_source_unit": _rounded(self.pixels_per_source_unit),
            "policy": (
                "isotropic full-window fit frozen before frame 0; no per-frame "
                "zoom, pan, rotation, or origin change"
            ),
        }


def freeze_map_viewport(
    positions: np.ndarray,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> MapViewport:
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError("map positions must be a non-empty Nx2 array")
    minima = points.min(axis=0)
    maxima = points.max(axis=0)
    center = (minima + maxima) / 2.0
    extent = float((maxima - minima).max())
    if not math.isfinite(extent) or extent < config.minimum_planar_span:
        raise ValueError("trajectory is too small to freeze a map viewport")
    drawable = config.panel_size - 2 * config.panel_path_padding
    scale = float(drawable / extent)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("map viewport scale is invalid")
    return MapViewport(
        center_map=center,
        pixels_per_source_unit=scale,
        panel_size=config.panel_size,
        path_padding=config.panel_path_padding,
    )
