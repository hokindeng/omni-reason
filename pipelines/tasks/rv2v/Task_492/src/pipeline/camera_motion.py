"""Offline publisher 3D motion filter; manual regions supply subject scope.

World-space source tracks are projected through the FIRST camera throughout.
The original source 2D positions remain the only rendering coordinates.
Require valid projection at every frame to reject camera-plane crossings rather
than letting arbitrarily large projected displacement qualify as useful motion.
This conservative rule is verified against the frozen native source annotations.
"""
import numpy as np


def fixed_camera_motion(world_xyz, first_intrinsics, first_extrinsics,
                        native_size=(960, 540), output_size=(640, 360),
                        minimum_pixels=12.0, depth_epsilon=1e-6):
    xyz = np.asarray(world_xyz, dtype=np.float64)
    k = np.asarray(first_intrinsics, dtype=np.float64)
    e = np.asarray(first_extrinsics, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or xyz.shape[0] < 2 or xyz.shape[1] < 1:
        raise ValueError('Expected at least two frames of nonempty world-space tracks')
    if k.shape != (3, 3) or e.shape != (4, 4):
        raise ValueError('Expected 3x3 intrinsics and 4x4 world-to-camera extrinsics')
    if not np.isfinite(k).all() or not np.isfinite(e).all():
        raise ValueError('Nonfinite camera matrices')
    if (not np.allclose(e[3], [0, 0, 0, 1])
            # Source rotations have measured ~0.0005 orthogonality error.
            # Accept quantization within 0.001; never rewrite the source matrix.
            or not np.allclose(e[:3, :3] @ e[:3, :3].T, np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(e[:3, :3]), 1, atol=1e-3)):
        raise ValueError('Extrinsics must represent a rigid world-to-camera transform')
    if not np.allclose(k[2], [0, 0, 1]) or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError('Expected positive focal lengths and pinhole intrinsics')
    native = np.asarray(native_size, dtype=float)
    output = np.asarray(output_size, dtype=float)
    if (native.shape != (2,) or output.shape != (2,)
            or not np.isfinite(np.r_[native, output]).all()
            or (native <= 0).any() or (output <= 0).any()):
        raise ValueError('Image dimensions must be finite positive width/height pairs')
    if not np.isfinite(minimum_pixels) or minimum_pixels <= 0:
        raise ValueError('Motion threshold must be finite and positive')
    if not np.isfinite(depth_epsilon) or depth_epsilon <= 0:
        raise ValueError('Depth epsilon must be finite and positive')
    with np.errstate(invalid='ignore', over='ignore', divide='ignore'):
        camera = xyz @ e[:3, :3].T + e[:3, 3]
        projection = camera @ k.T
        valid = (np.isfinite(projection).all(axis=2)
                 & (camera[:, :, 2] > depth_epsilon)
                 & (projection[:, :, 2] > depth_epsilon))
        uv = np.full(xyz.shape[:2] + (2,), np.nan)
        np.divide(projection[:, :, :2], projection[:, :, 2:3],
                  out=uv, where=valid[:, :, None])
        uv *= output / native
        valid &= np.isfinite(uv).all(axis=2)
        displacement = np.linalg.norm(uv - uv[:1], axis=2)
    eligible_projection = valid.all(axis=0) & np.isfinite(displacement).all(axis=0)
    motion = np.full(xyz.shape[1], np.nan)
    motion[eligible_projection] = np.percentile(displacement[:, eligible_projection], 90, axis=0)
    accepted = eligible_projection & (motion >= minimum_pixels)
    reasons = np.where(~eligible_projection, 'invalid_fixed_camera_projection',
                       np.where(accepted, 'moving', 'below_motion_threshold'))
    return {'motion_p90_pixels': motion, 'accepted': accepted,
            'reason': reasons, 'valid_projection_frames': valid.sum(axis=0)}

