"""Small, dependency-light SE(3), cuboid, and camera projection helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SE3:
    rotation: np.ndarray
    translation: np.ndarray

    def transform(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=np.float64)
        return values @ self.rotation.T + self.translation

    def inverse(self) -> "SE3":
        rotation = self.rotation.T
        return SE3(rotation=rotation, translation=-(rotation @ self.translation))

    def compose(self, other: "SE3") -> "SE3":
        return SE3(
            rotation=self.rotation @ other.rotation,
            translation=self.rotation @ other.translation + self.translation,
        )


def quaternion_to_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    quaternion = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("zero-length quaternion")
    w, x, y, z = quaternion / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def se3_from_row(row: dict[str, object]) -> SE3:
    return SE3(
        rotation=quaternion_to_matrix(
            float(row["qw"]), float(row["qx"]), float(row["qy"]), float(row["qz"])
        ),
        translation=np.asarray(
            [float(row["tx_m"]), float(row["ty_m"]), float(row["tz_m"])],
            dtype=np.float64,
        ),
    )


def cuboid_vertices(row: dict[str, object]) -> np.ndarray:
    signs = np.asarray(
        [
            [+1, +1, +1],
            [+1, -1, +1],
            [+1, -1, -1],
            [+1, +1, -1],
            [-1, +1, +1],
            [-1, -1, +1],
            [-1, -1, -1],
            [-1, +1, -1],
        ],
        dtype=np.float64,
    )
    dimensions = np.asarray(
        [float(row["length_m"]), float(row["width_m"]), float(row["height_m"])],
        dtype=np.float64,
    )
    return se3_from_row(row).transform(signs * dimensions / 2.0)


def motion_compensate_points(
    points_ego_annotation: np.ndarray,
    city_se3_ego_annotation: SE3,
    city_se3_ego_camera: SE3,
) -> np.ndarray:
    return city_se3_ego_camera.inverse().transform(
        city_se3_ego_annotation.transform(points_ego_annotation)
    )


@dataclass(frozen=True)
class Camera:
    ego_se3_camera: SE3
    intrinsic: np.ndarray
    width: int
    height: int

    def ego_to_camera(self, points_ego: np.ndarray) -> np.ndarray:
        return self.ego_se3_camera.inverse().transform(points_ego)

    def project_camera(
        self, points_camera: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points_camera, dtype=np.float64)
        homogeneous = points @ self.intrinsic.T
        uv = homogeneous[:, :2] / homogeneous[:, 2:3]
        valid = (
            (points[:, 2] > 0.05)
            & np.isfinite(uv).all(axis=1)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < self.width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < self.height)
        )
        return uv, valid

    def project_ego(
        self, points_ego: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        points_camera = self.ego_to_camera(points_ego)
        uv, valid = self.project_camera(points_camera)
        return uv, points_camera, valid


def camera_from_rows(
    extrinsic: dict[str, object], intrinsic: dict[str, object]
) -> Camera:
    matrix = np.eye(3, dtype=np.float64)
    matrix[0, 0] = float(intrinsic["fx_px"])
    matrix[1, 1] = float(intrinsic["fy_px"])
    matrix[0, 2] = float(intrinsic["cx_px"])
    matrix[1, 2] = float(intrinsic["cy_px"])
    return Camera(
        ego_se3_camera=se3_from_row(extrinsic),
        intrinsic=matrix,
        width=int(intrinsic["width_px"]),
        height=int(intrinsic["height_px"]),
    )
