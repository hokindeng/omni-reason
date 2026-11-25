"""GigaHands world-to-camera calibration and fully specified natural-language view."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from .config import CAMERA_A, CAMERA_B


def read_calibration(path: Path) -> dict:
    cameras = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        values = line.split()
        if len(values) != 19:
            raise ValueError('Unexpected calibration record')
        name = values[11]
        if name not in (CAMERA_A, *CAMERA_B):
            continue
        v = np.array([float(x) for x in values[:11] + values[12:]])
        if not np.isfinite(v).all() or name in cameras:
            raise ValueError('Invalid or duplicate camera')
        if (int(values[1]), int(values[2])) != (1280, 720) or min(float(values[3]), float(values[4])) <= 0:
            raise ValueError('Unexpected calibration dimensions or focal length')
        w, x, y, z = map(float, values[12:16])
        rotation = np.array([[1-2*y*y-2*z*z, 2*x*y-2*w*z, 2*x*z+2*w*y],
                             [2*x*y+2*w*z, 1-2*x*x-2*z*z, 2*y*z-2*w*x],
                             [2*x*z-2*w*y, 2*y*z+2*w*x, 1-2*x*x-2*y*y]])
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(rotation), 1):
            raise ValueError('Invalid camera rotation')
        cameras[name] = dict(rotation=rotation, translation=np.array(list(map(float, values[16:19]))),
                             intrinsics=list(map(float, values[3:7])), distortion=list(map(float, values[7:11])))
    if set(cameras) != {CAMERA_A, *CAMERA_B}:
        raise ValueError('Missing selected calibration')
    return cameras


def relative_view(cameras: dict, target: str) -> dict:
    if target not in CAMERA_B:
        raise ValueError('Unapproved target camera')
    a, b = cameras[CAMERA_A], cameras[target]
    ra, rb = a['rotation'], b['rotation']
    center_a, center_b = -ra.T @ a['translation'], -rb.T @ b['translation']
    center = ra @ (center_b - center_a)
    orientation = ra @ rb.T  # target camera basis, expressed in the input basis
    pitch = math.asin(float(np.clip(-orientation[2, 0], -1, 1)))
    if abs(math.cos(pitch)) < 1e-6:
        raise ValueError('Unsupported Euler singularity')
    roll = math.atan2(orientation[2, 1], orientation[2, 2])
    yaw = math.atan2(orientation[1, 0], orientation[0, 0])
    cx, cy, cz = np.cos([roll, pitch, yaw]); sx, sy, sz = np.sin([roll, pitch, yaw])
    rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    if not np.allclose(rz @ ry @ rx, orientation, atol=1e-6):
        raise ValueError('Relative orientation reconstruction failed')
    if not .25 < np.linalg.norm(center) < .45:
        raise ValueError('Unexpected adjacent camera baseline')
    return {'center_m': np.round(center, 9).tolist(),
            'axis_rotations_deg': np.round(np.degrees([roll, pitch, yaw]), 9).tolist(),
            'intrinsics_px': b['intrinsics'], 'distortion': b['distortion'],
            'input_intrinsics_px': a['intrinsics'], 'input_distortion': a['distortion']}


def prompt(view: dict) -> str:
    center = ', '.join(f'{x:.6f}' for x in view['center_m'])
    angles = ', '.join(f'{x:.6f}' for x in view['axis_rotations_deg'])
    intrinsics = ', '.join(f'{x:.6f}' for x in view['intrinsics_px'])
    distortion = ', '.join(f'{x:.9f}' for x in view['distortion'])
    source_intrinsics = ', '.join(f'{x:.6f}' for x in view['input_intrinsics_px'])
    source_distortion = ', '.join(f'{x:.9f}' for x in view['input_distortion'])
    return (f'Show the same hand-object interaction from the specified nearby camera, preserving '
            f'the action, objects, capture interval and frame order. Use the input camera as the origin '
            f'with positive x right, y down and z forward. The input pixel intrinsics '
            f'(fx, fy, cx, cy) are ({source_intrinsics}), and its Brown lens distortion '
            f'(k1, k2, p1, p2) is ({source_distortion}). Place the target camera center at '
            f'({center}) meters in that coordinate system. Starting with camera axes parallel to '
            f'the input axes, apply right-hand-rule rotations of ({angles}) degrees about the fixed '
            f'input x, then y, then z axes. Render the full 1280 by 720 pixel view at 30 frames per '
            f'second with exactly the input frame count. Use pixel intrinsics (fx, fy, cx, cy) = '
            f'({intrinsics}) and Brown lens distortion (k1, k2, p1, p2) = ({distortion}), with zero '
            f'skew and no additional distortion terms. Preserve the scene appearance and natural '
            f'occlusions of that viewpoint.\n')
