"""Deterministic sensor-grounded overflow-status estimates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import MAX_SENSOR_EDGE_HOLD_MS


@dataclass(frozen=True)
class OverflowSeries:
    received_fraction: np.ndarray
    status: tuple[str, ...]
    initial_mass_g: float
    final_mass_g: float
    transferred_ml: float
    receiver_capacity_ml: float


def cylinder_capacity_ml(diameter_mm: float, height_mm: float) -> float:
    if diameter_mm <= 0 or height_mm <= 0:
        raise ValueError("container dimensions must be positive")
    return math.pi * (diameter_mm / 2.0) ** 2 * height_mm / 1000.0


def _rotation(angles_degrees: np.ndarray) -> np.ndarray:
    azimuth, elevation, roll = np.deg2rad(angles_degrees)
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    ce, se = math.cos(elevation), math.sin(elevation)
    cr, sr = math.cos(roll), math.sin(roll)
    rz = np.array(((ca, -sa, 0), (sa, ca, 0), (0, 0, 1)), dtype=np.float64)
    ry = np.array(((ce, 0, se), (0, 1, 0), (-se, 0, ce)), dtype=np.float64)
    rx = np.array(((1, 0, 0), (0, cr, -sr), (0, sr, cr)), dtype=np.float64)
    return rz @ ry @ rx


def _interp(times: np.ndarray, values: np.ndarray, frame_times: np.ndarray) -> np.ndarray:
    if (
        frame_times[0] < times[0] - MAX_SENSOR_EDGE_HOLD_MS
        or frame_times[-1] > times[-1] + MAX_SENSOR_EDGE_HOLD_MS
    ):
        raise ValueError("video timeline exceeds synchronized sensor coverage")
    return np.column_stack(
        [np.interp(frame_times, times, values[:, column]) for column in range(values.shape[1])]
    )


def overflow_status(fraction: float) -> str:
    if fraction >= 1.0:
        return "OVERFLOW"
    if fraction >= 0.85:
        return "NEAR_FULL"
    if fraction >= 0.70:
        return "WATCH"
    return "SAFE"


def estimate_overflow(
    frame_times_ms: np.ndarray,
    force: np.ndarray,
    pose: np.ndarray,
    empty_ft: np.ndarray,
    initial_ft: np.ndarray,
    final_ft: np.ndarray,
    receiver_dimensions_mm: tuple[int, int],
) -> OverflowSeries:
    if len(frame_times_ms) < 2 or np.any(np.diff(frame_times_ms) <= 0):
        raise ValueError("frame timestamps must be strictly increasing")
    if force.shape[1] != 7 or pose.shape[1] != 15:
        raise ValueError("unexpected force or pose shape")
    force_at_frames = _interp(force[:, 0], force[:, 1:7], frame_times_ms)
    pose_at_frames = _interp(pose[:, 0], pose[:, 1:15], frame_times_ms)
    if not np.isfinite(force_at_frames).all() or not np.isfinite(pose_at_frames).all():
        raise ValueError("non-finite synchronized signals")

    initial_mass_g = float(np.linalg.norm(initial_ft[:3] - empty_ft[:3]) * 1000.0)
    final_mass_g = float(np.linalg.norm(final_ft[:3] - empty_ft[:3]) * 1000.0)
    if not 5.0 <= initial_mass_g <= 2_000.0:
        raise ValueError(f"implausible initial water mass: {initial_mass_g:.3f} g")
    final_mass_g = float(np.clip(final_mass_g, 0.0, initial_mass_g))
    transferred_ml = max(0.0, initial_mass_g - final_mass_g)

    rotations = [_rotation(row[4:7]) for row in pose_at_frames]
    initial_axis = rotations[0][:, 2]
    tilt = np.asarray(
        [
            math.degrees(
                math.acos(float(np.clip(np.dot(initial_axis, matrix[:, 2]), -1.0, 1.0)))
            )
            for matrix in rotations
        ],
        dtype=np.float64,
    )
    gate = np.clip(
        np.sin(np.deg2rad(tilt)) - math.sin(math.radians(20.0)), 0.0, None
    )
    seconds = (frame_times_ms - frame_times_ms[0]) / 1000.0
    increments = 0.5 * (gate[1:] + gate[:-1]) * np.diff(seconds)
    cumulative = np.concatenate(([0.0], np.cumsum(increments)))
    progress = np.zeros_like(cumulative) if cumulative[-1] <= 1e-9 else cumulative / cumulative[-1]
    receiver_capacity = cylinder_capacity_ml(*receiver_dimensions_mm)
    received_fraction = np.clip(transferred_ml * progress / receiver_capacity, 0.0, 1.5)
    statuses = tuple(overflow_status(float(value)) for value in received_fraction)
    return OverflowSeries(
        received_fraction=received_fraction,
        status=statuses,
        initial_mass_g=initial_mass_g,
        final_mass_g=final_mass_g,
        transferred_ml=transferred_ml,
        receiver_capacity_ml=receiver_capacity,
    )
