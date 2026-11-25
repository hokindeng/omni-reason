"""Small, independently testable camera and surface-distance primitives."""

from __future__ import annotations

import numpy as np


def transform_points(points, rotation, translation):
    points = np.asarray(points, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError("rotation/translation shapes must be (3,3)/(3,)")
    if not np.isfinite(points).all() or not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        raise ValueError("non-finite geometry")
    return points @ rotation.T + translation


def project_points(points_world, intrinsic, rotation, translation, minimum_depth=1e-8):
    camera_points = transform_points(points_world, rotation, translation)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
        raise ValueError("intrinsic must be a finite (3,3) matrix")
    depth = camera_points[:, 2]
    valid = depth > minimum_depth
    pixels = np.full((len(camera_points), 2), np.nan, dtype=np.float64)
    homogeneous = camera_points[valid] @ intrinsic.T
    pixels[valid] = homogeneous[:, :2] / homogeneous[:, 2:3]
    return pixels, depth, valid


def classify_distances(distances_m, policy):
    distances = np.asarray(distances_m, dtype=np.float64)
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("surface distances must be finite and non-negative")
    labels = np.full(distances.shape, "none", dtype="<U9")
    labels[distances <= policy.proximity_threshold_m] = "proximity"
    labels[distances <= policy.contact_threshold_m] = "contact"
    return labels

