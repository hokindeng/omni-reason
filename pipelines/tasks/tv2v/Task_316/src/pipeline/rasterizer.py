"""Deterministic CPU z-buffer rasterization in the original distorted RGB view."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np
from numba import njit

from .camera import CameraCalibration


@njit
def _rasterize_codes(projected, depth, faces, face_codes, width, height):
    """Rasterize projected triangles with perspective-correct camera depth."""

    output_depth = np.full((height, width), np.inf, dtype=np.float64)
    output_codes = np.zeros((height, width), dtype=np.uint8)
    for face_index in range(len(faces)):
        i0, i1, i2 = faces[face_index]
        z0, z1, z2 = depth[i0], depth[i1], depth[i2]
        if z0 <= 1e-8 or z1 <= 1e-8 or z2 <= 1e-8:
            continue
        x0, y0 = projected[i0]
        x1, y1 = projected[i1]
        x2, y2 = projected[i2]
        if not (
            np.isfinite(x0)
            and np.isfinite(y0)
            and np.isfinite(x1)
            and np.isfinite(y1)
            and np.isfinite(x2)
            and np.isfinite(y2)
        ):
            continue
        low_x = min(x0, x1, x2)
        high_x = max(x0, x1, x2)
        low_y = min(y0, y1, y2)
        high_y = max(y0, y1, y2)
        if high_x < 0.0 or high_y < 0.0 or low_x >= width or low_y >= height:
            continue
        min_x = max(0, int(np.floor(low_x)))
        max_x = min(width - 1, int(np.ceil(high_x)))
        min_y = max(0, int(np.floor(low_y)))
        max_y = min(height - 1, int(np.ceil(high_y)))
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) <= 1e-12:
            continue
        code = face_codes[face_index]
        for pixel_y in range(min_y, max_y + 1):
            sample_y = pixel_y + 0.5
            for pixel_x in range(min_x, max_x + 1):
                sample_x = pixel_x + 0.5
                weight0 = (
                    (y1 - y2) * (sample_x - x2) + (x2 - x1) * (sample_y - y2)
                ) / denominator
                weight1 = (
                    (y2 - y0) * (sample_x - x2) + (x0 - x2) * (sample_y - y2)
                ) / denominator
                weight2 = 1.0 - weight0 - weight1
                if weight0 < -1e-10 or weight1 < -1e-10 or weight2 < -1e-10:
                    continue
                inverse_depth = weight0 / z0 + weight1 / z1 + weight2 / z2
                if inverse_depth <= 0.0:
                    continue
                candidate_depth = 1.0 / inverse_depth
                current_depth = output_depth[pixel_y, pixel_x]
                if candidate_depth < current_depth - 1e-10 or (
                    abs(candidate_depth - current_depth) <= 1e-10
                    and code < output_codes[pixel_y, pixel_x]
                ):
                    output_depth[pixel_y, pixel_x] = candidate_depth
                    output_codes[pixel_y, pixel_x] = code
    return output_codes, output_depth


def distorted_pixel_lookup(
    calibration: CameraCalibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Map each distorted destination pixel to its undistorted source coordinate."""

    x, y = np.meshgrid(
        np.arange(calibration.width, dtype=np.float32),
        np.arange(calibration.height, dtype=np.float32),
    )
    distorted = np.column_stack((x.ravel(), y.ravel())).reshape(-1, 1, 2)
    undistorted = cv2.undistortPoints(
        distorted,
        np.asarray(calibration.intrinsic),
        np.asarray(calibration.distortion),
        P=np.asarray(calibration.intrinsic),
    ).reshape(calibration.height, calibration.width, 2)
    if not np.isfinite(undistorted).all():
        raise ValueError("camera distortion produced a non-finite pixel lookup")
    return undistorted[:, :, 0], undistorted[:, :, 1]


def _validated_geometry(vertices, faces, face_codes):
    vertices = np.asarray(vertices, dtype=np.float64)
    raw_faces = np.asarray(faces)
    raw_codes = np.asarray(face_codes)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 3
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("render vertices must be a finite (N,3) array with N >= 3")
    if (
        raw_faces.ndim != 2
        or raw_faces.shape[1] != 3
        or len(raw_faces) < 1
        or not np.issubdtype(raw_faces.dtype, np.integer)
    ):
        raise ValueError("render faces must be an integer (M,3) array")
    faces = raw_faces.astype(np.int64, copy=False)
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("render faces contain out-of-range vertex indices")
    if (
        raw_codes.shape != (len(faces),)
        or not np.issubdtype(raw_codes.dtype, np.integer)
        or np.any(raw_codes < 1)
        or np.any(raw_codes > 255)
    ):
        raise ValueError("render face codes must be integer values in [1,255]")
    return vertices, faces, raw_codes.astype(np.uint8, copy=False)


def rasterize_distorted_mesh_layers(
    geometries: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],
    calibration: CameraCalibration,
    *,
    pixel_lookup: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize world-space meshes into z-buffered categorical layers and metric depth."""

    all_vertices = []
    all_faces = []
    all_codes = []
    offset = 0
    for vertices, faces, codes in geometries:
        vertices, faces, codes = _validated_geometry(vertices, faces, codes)
        camera_vertices = vertices @ calibration.rotation.T + calibration.translation
        all_vertices.append(camera_vertices)
        all_faces.append(faces + offset)
        all_codes.append(codes)
        offset += len(camera_vertices)
    if not all_vertices:
        raise ValueError("at least one render geometry is required")
    vertices_camera = np.concatenate(all_vertices, axis=0)
    faces = np.concatenate(all_faces, axis=0)
    face_codes = np.concatenate(all_codes, axis=0)
    depth = vertices_camera[:, 2]
    projected = np.full((len(vertices_camera), 2), np.nan, dtype=np.float64)
    valid = depth > 1e-8
    projected[valid, 0] = (
        calibration.intrinsic[0, 0] * vertices_camera[valid, 0] / depth[valid]
        + calibration.intrinsic[0, 2]
    )
    projected[valid, 1] = (
        calibration.intrinsic[1, 1] * vertices_camera[valid, 1] / depth[valid]
        + calibration.intrinsic[1, 2]
    )
    codes_undistorted, depth_undistorted = _rasterize_codes(
        projected,
        depth,
        faces,
        face_codes,
        calibration.width,
        calibration.height,
    )
    depth_undistorted[~np.isfinite(depth_undistorted)] = 0.0
    if pixel_lookup is None:
        pixel_lookup = distorted_pixel_lookup(calibration)
    map_x, map_y = pixel_lookup
    expected_shape = (calibration.height, calibration.width)
    if (
        np.asarray(map_x).shape != expected_shape
        or np.asarray(map_y).shape != expected_shape
        or not np.isfinite(map_x).all()
        or not np.isfinite(map_y).all()
    ):
        raise ValueError("pixel lookup must contain two finite camera-sized arrays")
    codes_distorted = cv2.remap(
        codes_undistorted,
        np.asarray(map_x, dtype=np.float32),
        np.asarray(map_y, dtype=np.float32),
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    depth_distorted = cv2.remap(
        depth_undistorted,
        np.asarray(map_x, dtype=np.float32),
        np.asarray(map_y, dtype=np.float32),
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    depth_distorted[codes_distorted == 0] = 0.0
    return codes_distorted, depth_distorted


def composite_categorical_overlay(
    frame_bgr,
    codes,
    palette_bgr,
    alpha_numerators,
) -> tuple[np.ndarray, np.ndarray]:
    """Integer-alpha composite while preserving every pixel outside categorical support."""

    frame = np.asarray(frame_bgr)
    codes = np.asarray(codes)
    palette = np.asarray(palette_bgr)
    alphas = np.asarray(alpha_numerators)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("frame must be an HxWx3 uint8 BGR array")
    if codes.shape != frame.shape[:2] or codes.dtype != np.uint8:
        raise ValueError("codes must be a frame-sized uint8 array")
    if palette.shape != (256, 3) or palette.dtype != np.uint8:
        raise ValueError("palette must be a (256,3) uint8 BGR array")
    if alphas.shape != (256,) or alphas.dtype != np.uint8 or alphas[0] != 0:
        raise ValueError(
            "alpha numerators must be a (256,) uint8 array with zero background"
        )
    support = codes != 0
    result = frame.copy()
    if support.any():
        source = frame[support].astype(np.uint16)
        color = palette[codes[support]].astype(np.uint16)
        alpha = alphas[codes[support]].astype(np.uint16)[:, None]
        result[support] = ((255 - alpha) * source + alpha * color + 127) // 255
    return result, support
