from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def pose_matrix(pose: dict[str, object]) -> np.ndarray:
    heading = pose["heading"]
    position = pose["position"]
    if not isinstance(heading, dict) or not isinstance(position, dict):
        raise ValueError("Pose must contain heading and position objects")
    rotation = Rotation.from_quat(
        [heading["x"], heading["y"], heading["z"], heading["w"]]
    ).as_matrix()
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = [position["x"], position["y"], position["z"]]
    return transform


def world_to_camera(points_world: np.ndarray, pose: dict[str, object]) -> np.ndarray:
    transform = pose_matrix(pose)
    return (transform[:3, :3].T @ (points_world - transform[:3, 3]).T).T


def camera_frustum_mask(
    points_world: np.ndarray,
    pose: dict[str, object],
    intrinsics: dict[str, float],
    *,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    points = world_to_camera(points_world, pose)
    depth = points[:, 2]
    positive = depth > 0.05
    safe_depth = np.where(positive, depth, 1.0)
    u = intrinsics["fx"] * points[:, 0] / safe_depth + intrinsics["cx"]
    v = intrinsics["fy"] * points[:, 1] / safe_depth + intrinsics["cy"]
    return positive & (u >= 0.0) & (u < image_width) & (v >= 0.0) & (v < image_height)
