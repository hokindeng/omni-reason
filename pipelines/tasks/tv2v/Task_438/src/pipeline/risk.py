"""Constant-relative-velocity TTC estimation in the current ego frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    EGO_FRONT_M,
    EGO_HALF_WIDTH_M,
    EGO_REAR_M,
    HIGH_RISK_SECONDS,
    LOW_RISK_SECONDS,
    MEDIUM_RISK_SECONDS,
    TTC_HORIZON_SECONDS,
)
from .geometry import SE3


@dataclass(frozen=True)
class ActorRisk:
    relative_velocity_xy_mps: tuple[float, float]
    ttc_seconds: float | None
    level: str


def _axis_interval(
    position: float, velocity: float, lower: float, upper: float
) -> tuple[float, float] | None:
    if abs(velocity) < 1e-9:
        return (-np.inf, np.inf) if lower <= position <= upper else None
    first = (lower - position) / velocity
    second = (upper - position) / velocity
    return min(first, second), max(first, second)


def time_to_footprint_intersection(
    center_xy_m: np.ndarray,
    velocity_xy_mps: np.ndarray,
    actor_length_m: float,
    actor_width_m: float,
) -> float | None:
    """Return first intersection of conservative axis-aligned actor/ego footprints."""
    x_interval = _axis_interval(
        float(center_xy_m[0]),
        float(velocity_xy_mps[0]),
        -EGO_REAR_M - actor_length_m / 2.0,
        EGO_FRONT_M + actor_length_m / 2.0,
    )
    y_interval = _axis_interval(
        float(center_xy_m[1]),
        float(velocity_xy_mps[1]),
        -EGO_HALF_WIDTH_M - actor_width_m / 2.0,
        EGO_HALF_WIDTH_M + actor_width_m / 2.0,
    )
    if x_interval is None or y_interval is None:
        return None
    enter = max(0.0, x_interval[0], y_interval[0])
    leave = min(x_interval[1], y_interval[1])
    if enter > leave or enter > TTC_HORIZON_SECONDS or leave < 0.0:
        return None
    return float(enter)


def risk_level(ttc_seconds: float | None) -> str:
    if ttc_seconds is None:
        return "NONE"
    if ttc_seconds <= HIGH_RISK_SECONDS:
        return "HIGH"
    if ttc_seconds <= MEDIUM_RISK_SECONDS:
        return "MEDIUM"
    if ttc_seconds <= LOW_RISK_SECONDS:
        return "LOW"
    return "NONE"


def finite_difference_velocity(
    times_ns: list[int], positions_city_m: list[np.ndarray]
) -> dict[int, np.ndarray]:
    result: dict[int, np.ndarray] = {}
    for index, timestamp_ns in enumerate(times_ns):
        left = max(0, index - 1)
        right = min(len(times_ns) - 1, index + 1)
        elapsed = (times_ns[right] - times_ns[left]) / 1e9
        if left == right or elapsed <= 0.0 or elapsed > 0.5:
            result[timestamp_ns] = np.zeros(3, dtype=np.float64)
        else:
            result[timestamp_ns] = (
                positions_city_m[right] - positions_city_m[left]
            ) / elapsed
    return result


def build_risk_lookup(
    annotation_rows: list[dict[str, object]], poses: dict[int, SE3]
) -> dict[tuple[int, str], ActorRisk]:
    tracks: dict[str, list[dict[str, object]]] = {}
    for row in annotation_rows:
        tracks.setdefault(str(row["track_uuid"]), []).append(row)

    ego_times = sorted({int(row["timestamp_ns"]) for row in annotation_rows})
    ego_positions = [poses[timestamp].translation for timestamp in ego_times]
    ego_velocity = finite_difference_velocity(ego_times, ego_positions)
    result: dict[tuple[int, str], ActorRisk] = {}
    for track_uuid, rows in tracks.items():
        ordered = sorted(rows, key=lambda row: int(row["timestamp_ns"]))
        times = [int(row["timestamp_ns"]) for row in ordered]
        positions_city = [
            poses[timestamp].transform(
                np.asarray(
                    [float(row["tx_m"]), float(row["ty_m"]), float(row["tz_m"])],
                    dtype=np.float64,
                )
            )
            for timestamp, row in zip(times, ordered)
        ]
        object_velocity = finite_difference_velocity(times, positions_city)
        for timestamp, row in zip(times, ordered):
            pose = poses[timestamp]
            relative_velocity_ego = pose.rotation.T @ (
                object_velocity[timestamp] - ego_velocity[timestamp]
            )
            center_xy = np.asarray([float(row["tx_m"]), float(row["ty_m"])])
            ttc = time_to_footprint_intersection(
                center_xy,
                relative_velocity_ego[:2],
                float(row["length_m"]),
                float(row["width_m"]),
            )
            result[(timestamp, track_uuid)] = ActorRisk(
                relative_velocity_xy_mps=(
                    float(relative_velocity_ego[0]),
                    float(relative_velocity_ego[1]),
                ),
                ttc_seconds=ttc,
                level=risk_level(ttc),
            )
    return result
