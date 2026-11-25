"""Dense ground-relative displacement from VKITTI depth, flow and camera poses."""

import numpy as np


def camera_points(depth_cm, intrinsics):
    if depth_cm.ndim != 2 or depth_cm.dtype != np.uint16:
        raise ValueError("Require native uint16 axial depth in centimetres")
    fx, fy, cx, cy = map(float, intrinsics)
    if min(fx, fy) <= 0:
        raise ValueError("Invalid intrinsics")
    y, x = np.indices(depth_cm.shape)
    z = depth_cm.astype(np.float64) * 0.01
    return np.stack([(x - cx) * z / fx, (y - cy) * z / fy, z], axis=-1)


def check_pose(extrinsic):
    e = np.asarray(extrinsic, np.float64)
    if e.shape != (4, 4) or not np.allclose(e[3], [0, 0, 0, 1], atol=1e-7):
        raise ValueError("Expected world-to-camera 4x4 extrinsic")
    r = e[:3, :3]
    if (
        not np.allclose(r.T @ r, np.eye(3), atol=2e-5)
        or abs(np.linalg.det(r) - 1) > 2e-5
    ):
        raise ValueError("Extrinsic rotation is not a proper rotation")
    return e


def compensate(points_t, camera_flow, extrinsic_t, extrinsic_next):
    """Transform both observations of each surface point to the same world frame.

    Native flow is P_next_in_next_camera - P_t_in_t_camera. Arrays use row
    vectors; inverse world-to-camera transform is (P_camera - translation) @ R.
    Return world displacement, without class-based motion suppression.
    """
    e0, e1 = check_pose(extrinsic_t), check_pose(extrinsic_next)
    p, f = np.asarray(points_t, np.float64), np.asarray(camera_flow, np.float64)
    if p.shape != f.shape or p.shape[-1] != 3:
        raise ValueError("Point/flow shapes differ")
    world0 = (p - e0[:3, 3]) @ e0[:3, :3]
    world1 = (p + f - e1[:3, 3]) @ e1[:3, :3]
    return world1 - world0


def magnitude_from_native(depth_cm, native_rgb16, intrinsics, e0, e1, class_valid):
    if native_rgb16.dtype != np.uint16 or native_rgb16.shape != depth_cm.shape + (3,):
        raise ValueError("Require aligned native RGB16 scene flow")
    f = 20 * native_rgb16.astype(np.float64) / 65535 - 10
    p = camera_points(depth_cm, intrinsics)
    displacement = compensate(p, f, e0, e1)
    # Source flow clips each axis at +/-10 m. Saturated values cannot recover
    # the physical displacement and must not be displayed as reliable motion.
    valid = (
        np.asarray(class_valid, bool)
        & (depth_cm > 0)
        & (depth_cm < 65535)
        & np.all((native_rgb16 > 0) & (native_rgb16 < 65535), axis=-1)
        & (p[..., 2] + f[..., 2] > 0)
        & np.isfinite(displacement).all(axis=-1)
    )
    return np.linalg.norm(displacement, axis=-1), np.linalg.norm(f, axis=-1), valid


def heat_colors(magnitude, valid, template):
    stops = template["color_stops_m_rgb"]
    values = np.array([s[0] for s in stops], np.float64)
    colors = np.array([s[1] for s in stops], np.float64)
    if values[0] != 0 or not np.all(np.diff(values) > 0):
        raise ValueError("Color stops must have increasing magnitudes starting at zero")
    m = np.asarray(magnitude, np.float64)
    m = np.where(m <= template["zero_tolerance_m"], 0, m)
    rgb = np.stack([np.interp(m, values, colors[:, c]) for c in range(3)], axis=-1)
    rgb = np.rint(rgb).astype(np.uint8)
    rgb[~np.asarray(valid, bool)] = template["invalid_rgb"]
    return rgb
