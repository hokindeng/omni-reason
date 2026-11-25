from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def pose_matrix(pose: dict[str, object]) -> np.ndarray:
    heading = pose["heading"]
    position = pose["position"]
    if not isinstance(heading, dict) or not isinstance(position, dict):
        raise ValueError("pose must contain heading and position objects")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_quat(
        [heading["x"], heading["y"], heading["z"], heading["w"]]
    ).as_matrix()
    transform[:3, 3] = [position["x"], position["y"], position["z"]]
    return transform


def project_world_points(
    points_world: np.ndarray,
    pose: dict[str, object],
    intrinsics: dict[str, float],
    *,
    source_width: int,
    source_height: int,
    output_width: int,
    output_height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    transform = pose_matrix(pose)
    camera = (transform[:3, :3].T @ (points_world - transform[:3, 3]).T).T
    depth = camera[:, 2]
    valid_depth = depth > 0.05
    safe = np.where(valid_depth, depth, 1.0)
    u = intrinsics["fx"] * camera[:, 0] / safe + intrinsics["cx"]
    v = intrinsics["fy"] * camera[:, 1] / safe + intrinsics["cy"]
    valid = valid_depth & (u >= 0) & (u < source_width) & (v >= 0) & (v < source_height)
    u = np.rint(u[valid] * output_width / source_width).astype(np.int32)
    v = np.rint(v[valid] * output_height / source_height).astype(np.int32)
    u = np.clip(u, 0, output_width - 1)
    v = np.clip(v, 0, output_height - 1)
    return np.column_stack((u, v)), depth[valid], valid
