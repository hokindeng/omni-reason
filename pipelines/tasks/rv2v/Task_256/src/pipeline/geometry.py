"""Rigid transforms, pose interpolation, clipping, and camera projection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_CONFIG, PipelineConfig


@dataclass(frozen=True)
class Pose:
    """Ego-to-city transform using column-vector rotation semantics."""

    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation, dtype=np.float64)
        translation = np.asarray(self.translation, dtype=np.float64)
        if rotation.shape != (3, 3) or translation.shape != (3,):
            raise ValueError("Pose must contain a 3x3 rotation and 3-vector translation")
        if not np.all(np.isfinite(rotation)) or not np.all(np.isfinite(translation)):
            raise ValueError("Pose values must be finite")
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6):
            raise ValueError("Pose rotation must be orthonormal")
        if np.linalg.det(rotation) < 0.999 or np.linalg.det(rotation) > 1.001:
            raise ValueError("Pose rotation must be proper")
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    def ego_to_city(self, points: np.ndarray) -> np.ndarray:
        values = _points(points)
        return values @ self.rotation.T + self.translation

    def city_to_ego(self, points: np.ndarray) -> np.ndarray:
        values = _points(points)
        return (values - self.translation) @ self.rotation


def _points(points: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.all(np.isfinite(values)):
        raise ValueError("points must be finite Nx3 coordinates")
    return values


def matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Return canonical unit quaternion in (w, x, y, z) order."""
    r = np.asarray(rotation, dtype=np.float64)
    if r.shape != (3, 3):
        raise ValueError("rotation must be 3x3")
    trace = float(np.trace(r))
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    else:
        index = int(np.argmax(np.diag(r)))
        if index == 0:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
        elif index == 1:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) == 0:
        raise ValueError("quaternion must be a finite nonzero 4-vector")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp(left: np.ndarray, right: np.ndarray, fraction: float) -> np.ndarray:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("SLERP fraction must be in [0, 1]")
    q0 = np.asarray(left, dtype=np.float64) / np.linalg.norm(left)
    q1 = np.asarray(right, dtype=np.float64) / np.linalg.norm(right)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        result = q0 + fraction * (q1 - q0)
        return result / np.linalg.norm(result)
    theta = np.arccos(dot)
    scale = np.sin(theta)
    return (np.sin((1.0 - fraction) * theta) / scale) * q0 + (np.sin(fraction * theta) / scale) * q1


def interpolate_pose(
    timestamp_ns: int,
    timestamps_ns: np.ndarray,
    quaternions_wxyz: np.ndarray,
    translations_m: np.ndarray,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[Pose, str, int]:
    """Exact lookup first; otherwise linear translation plus quaternion SLERP."""
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    qs = np.asarray(quaternions_wxyz, dtype=np.float64)
    xyz = np.asarray(translations_m, dtype=np.float64)
    if ts.ndim != 1 or qs.shape != (len(ts), 4) or xyz.shape != (len(ts), 3):
        raise ValueError("pose-table shapes disagree")
    if len(ts) < 2 or np.any(ts[1:] <= ts[:-1]):
        raise ValueError("pose timestamps must be strictly increasing")
    index = int(np.searchsorted(ts, timestamp_ns))
    if index < len(ts) and int(ts[index]) == timestamp_ns:
        return Pose(quaternion_to_matrix(qs[index]), xyz[index]), "exact", 0
    if index == 0 or index == len(ts):
        raise ValueError("camera timestamp falls outside the AV2 pose table")
    left, right = index - 1, index
    gap = int(ts[right] - ts[left])
    if gap > config.maximum_pose_bracket_ns:
        raise ValueError(f"pose interpolation bracket {gap} ns exceeds frozen maximum")
    fraction = (timestamp_ns - int(ts[left])) / gap
    pose = Pose(
        quaternion_to_matrix(slerp(qs[left], qs[right], fraction)),
        xyz[left] + fraction * (xyz[right] - xyz[left]),
    )
    return pose, "linear-translation+slerp-rotation", gap


def _clip_segment_box(
    start: np.ndarray,
    end: np.ndarray,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    delta = end - start
    low, high = 0.0, 1.0
    for p, q in (
        (-delta[0], start[0] - x_min),
        (delta[0], x_max - start[0]),
        (-delta[1], start[1] - y_min),
        (delta[1], y_max - start[1]),
    ):
        if abs(float(p)) < 1e-12:
            if q < 0:
                return None
            continue
        ratio = float(q / p)
        if p < 0:
            low = max(low, ratio)
        else:
            high = min(high, ratio)
        if low > high:
            return None
    return start + low * delta, start + high * delta


def clip_polyline_to_roi(
    points_ego: np.ndarray,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, ...]:
    points = _points(points_ego)
    pieces: list[np.ndarray] = []
    current: list[np.ndarray] = []
    for start, end in zip(points[:-1], points[1:]):
        clipped = _clip_segment_box(
            start,
            end,
            x_min=config.roi_x_min_m,
            x_max=config.roi_x_max_m,
            y_min=config.roi_y_min_m,
            y_max=config.roi_y_max_m,
        )
        if clipped is None:
            if len(current) >= 2:
                pieces.append(np.vstack(current))
            current = []
            continue
        a, b = clipped
        if not current or not np.allclose(current[-1], a, atol=1e-8):
            if len(current) >= 2:
                pieces.append(np.vstack(current))
            current = [a]
        current.append(b)
    if len(current) >= 2:
        pieces.append(np.vstack(current))
    return tuple(pieces)


def ego_to_camera(points_ego: np.ndarray, extrinsic: dict[str, object]) -> np.ndarray:
    """Apply the official camera-to-ego extrinsic in the inverse direction."""
    points = _points(points_ego)
    rotation = np.asarray(extrinsic["rotation"], dtype=np.float64)
    translation = np.asarray(extrinsic["translation"], dtype=np.float64)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("camera extrinsic shape is invalid")
    return (points - translation) @ rotation


def project_camera_polyline(
    points_camera: np.ndarray,
    intrinsic: dict[str, object],
    *,
    width: int,
    height: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[tuple[tuple[int, int], tuple[int, int]], ...]:
    """Near-plane clip, pinhole project, then Liang-Barsky image clip."""
    points = _points(points_camera)
    k = np.asarray(intrinsic["K"], dtype=np.float64)
    if k.shape != (3, 3):
        raise ValueError("camera intrinsic K must be 3x3")
    result: list[tuple[tuple[int, int], tuple[int, int]]] = []
    near = config.camera_near_plane_m
    for original_a, original_b in zip(points[:-1], points[1:]):
        a, b = original_a.copy(), original_b.copy()
        if a[2] < near and b[2] < near:
            continue
        if a[2] < near or b[2] < near:
            fraction = (near - a[2]) / (b[2] - a[2])
            crossing = a + fraction * (b - a)
            if a[2] < near:
                a = crossing
            else:
                b = crossing
        projected = (k @ np.vstack([a, b]).T).T
        uv = projected[:, :2] / projected[:, 2:3]
        clipped = _clip_segment_box(
            np.array([uv[0, 0], uv[0, 1], 0.0]),
            np.array([uv[1, 0], uv[1, 1], 0.0]),
            x_min=0.0,
            x_max=float(width - 1),
            y_min=0.0,
            y_max=float(height - 1),
        )
        if clipped is None:
            continue
        first, second = clipped
        result.append(
            (
                (int(round(float(first[0]))), int(round(float(first[1])))),
                (int(round(float(second[0]))), int(round(float(second[1])))),
            )
        )
    return tuple(result)
