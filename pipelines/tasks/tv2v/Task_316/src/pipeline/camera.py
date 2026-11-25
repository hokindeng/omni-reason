"""Strict GigaHands camera parsing and distorted same-view projection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


GIGAHANDS_CAMERA_DTYPE = [
    ("cam_id", int),
    ("width", int),
    ("height", int),
    ("fx", float),
    ("fy", float),
    ("cx", float),
    ("cy", float),
    ("k1", float),
    ("k2", float),
    ("p1", float),
    ("p2", float),
    ("cam_name", "<U22"),
    ("qvecw", float),
    ("qvecx", float),
    ("qvecy", float),
    ("qvecz", float),
    ("tvecx", float),
    ("tvecy", float),
    ("tvecz", float),
]


@dataclass(frozen=True)
class CameraCalibration:
    """One immutable world-to-camera calibration in the source RGB pixel space."""

    name: str
    width: int
    height: int
    intrinsic: np.ndarray
    distortion: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray


@dataclass(frozen=True)
class ReprojectionSummary:
    """Auditable pixel-error distribution for one exact camera/frame binding."""

    median_error_px: float
    p95_error_px: float
    point_count: int


def _readonly(values, *, dtype=np.float64) -> np.ndarray:
    result = np.array(values, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def gigahands_qvec_to_rotation(qvec) -> np.ndarray:
    """Convert GigaHands/COLMAP ``[w,x,y,z]`` to its world-to-camera rotation."""

    qvec = np.asarray(qvec, dtype=np.float64)
    if qvec.shape != (4,) or not np.isfinite(qvec).all():
        raise ValueError("camera quaternion must be a finite (4,) array")
    norm = float(np.linalg.norm(qvec))
    if not np.isclose(norm, 1.0, rtol=0.0, atol=1e-5):
        raise ValueError(f"camera quaternion must have unit norm, got {norm}")
    # The audited upstream calls this expression with ``-qvec``. Quaternion sign does not change
    # the represented rotation, so using the normalized input here is exactly equivalent.
    w, x, y, z = qvec / norm
    rotation = np.array(
        [
            [1 - 2 * y**2 - 2 * z**2, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x**2 - 2 * z**2, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x**2 - 2 * y**2],
        ],
        dtype=np.float64,
    )
    if not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0.0, atol=1e-8):
        raise ValueError("camera quaternion produced a non-orthonormal rotation")
    return _readonly(rotation)


def read_gigahands_calibrations(path: Path) -> tuple[CameraCalibration, ...]:
    """Parse one official ``optim_params.txt`` without changing camera order."""

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"camera calibration is not a file: {path}")
    try:
        rows = np.atleast_1d(np.loadtxt(path, dtype=GIGAHANDS_CAMERA_DTYPE))
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"cannot parse GigaHands camera calibration: {path}") from exc
    if not len(rows):
        raise ValueError(f"camera calibration contains no rows: {path}")

    calibrations = []
    names = set()
    for row in rows:
        name = str(row["cam_name"])
        if not name or name in names:
            raise ValueError(f"camera names must be non-empty and unique: {name!r}")
        names.add(name)
        width, height = int(row["width"]), int(row["height"])
        if width < 1 or height < 1:
            raise ValueError(f"camera {name} has invalid dimensions {width}x{height}")
        intrinsic = np.array(
            [
                [row["fx"], 0.0, row["cx"]],
                [0.0, row["fy"], row["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        distortion = np.array(
            [row["k1"], row["k2"], row["p1"], row["p2"]], dtype=np.float64
        )
        translation = np.array(
            [row["tvecx"], row["tvecy"], row["tvecz"]], dtype=np.float64
        )
        if (
            not np.isfinite(intrinsic).all()
            or not np.isfinite(distortion).all()
            or not np.isfinite(translation).all()
            or intrinsic[0, 0] <= 0
            or intrinsic[1, 1] <= 0
        ):
            raise ValueError(f"camera {name} contains invalid intrinsic/extrinsic values")
        qvec = np.array(
            [row["qvecw"], row["qvecx"], row["qvecy"], row["qvecz"]],
            dtype=np.float64,
        )
        calibrations.append(
            CameraCalibration(
                name=name,
                width=width,
                height=height,
                intrinsic=_readonly(intrinsic),
                distortion=_readonly(distortion),
                rotation=gigahands_qvec_to_rotation(qvec),
                translation=_readonly(translation),
            )
        )
    return tuple(calibrations)


def project_distorted_points(
    points_world,
    calibration: CameraCalibration,
    *,
    minimum_depth: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points into the original distorted source RGB pixel space."""

    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("world points must be a finite (N,3) array")
    if not np.isfinite(minimum_depth) or minimum_depth <= 0:
        raise ValueError("minimum depth must be finite and positive")
    camera_points = points @ calibration.rotation.T + calibration.translation
    depth = camera_points[:, 2]
    valid = depth > minimum_depth
    rotation_vector = cv2.Rodrigues(np.asarray(calibration.rotation))[0]
    projected = cv2.projectPoints(
        np.ascontiguousarray(points),
        np.ascontiguousarray(rotation_vector),
        np.ascontiguousarray(calibration.translation.reshape(3, 1)),
        np.ascontiguousarray(calibration.intrinsic),
        np.ascontiguousarray(calibration.distortion),
    )[0][:, 0]
    projected[~valid] = np.nan
    return projected, depth, valid


def summarize_reprojection(
    projected_points,
    observed_keypoints,
    depth_valid,
    *,
    minimum_confidence: float = 0.0,
) -> ReprojectionSummary:
    """Summarize Euclidean pixel error after explicit confidence/depth filtering."""

    projected = np.asarray(projected_points, dtype=np.float64)
    observed = np.asarray(observed_keypoints, dtype=np.float64)
    depth_valid = np.asarray(depth_valid)
    if projected.ndim != 2 or projected.shape[1] != 2:
        raise ValueError("projected points must have shape (N,2)")
    if observed.shape != (len(projected), 3):
        raise ValueError("observed keypoints must have shape (N,3)")
    if depth_valid.shape != (len(projected),) or depth_valid.dtype != np.bool_:
        raise ValueError("depth-valid mask must be a boolean (N,) array")
    if not np.isfinite(minimum_confidence) or minimum_confidence < 0:
        raise ValueError("minimum confidence must be finite and non-negative")
    valid = (
        depth_valid
        & (observed[:, 2] > minimum_confidence)
        & np.isfinite(projected).all(axis=1)
        & np.isfinite(observed[:, :2]).all(axis=1)
    )
    if not valid.any():
        raise ValueError("no valid keypoints remain for reprojection summary")
    errors = np.linalg.norm(projected[valid] - observed[valid, :2], axis=1)
    return ReprojectionSummary(
        median_error_px=float(np.median(errors)),
        p95_error_px=float(np.percentile(errors, 95)),
        point_count=int(len(errors)),
    )
