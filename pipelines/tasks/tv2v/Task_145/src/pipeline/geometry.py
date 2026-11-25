"""ARKitScenes pose, cuboid, clipping, and projection geometry."""

from __future__ import annotations

import cv2
import numpy as np

EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def cuboid_corners(obj: dict) -> np.ndarray:
    obb = obj["segments"]["obbAligned"]
    half = np.asarray(obb["axesLengths"], dtype=np.float64) / 2.0
    centroid = np.asarray(obb["centroid"], dtype=np.float64)
    axes = np.asarray(obb["normalizedAxes"], dtype=np.float64).reshape(3, 3)
    if half.shape != (3,) or centroid.shape != (3,) or not np.isfinite(
        np.concatenate((half, centroid, axes.ravel()))
    ).all() or np.any(half <= 0):
        raise ValueError("invalid oriented 3D box")
    length, height, width = half
    local = np.asarray(
        [
            [length, height, width], [length, -height, width],
            [-length, -height, width], [-length, height, width],
            [length, height, -width], [length, -height, -width],
            [-length, -height, -width], [-length, height, -width],
        ],
        dtype=np.float64,
    )
    return local @ axes + centroid


def parse_pose(line: str) -> tuple[float, np.ndarray]:
    values = np.asarray(line.split(), dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError(f"invalid trajectory row: {line!r}")
    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, :3] = cv2.Rodrigues(values[1:4])[0]
    extrinsic[:3, 3] = values[4:7]
    # Official ARKitScenes convention used by the approved preview.
    camera_to_world = np.linalg.inv(extrinsic)
    return float(values[0]), camera_to_world


def clip_near(first: np.ndarray, second: np.ndarray, near: float) -> tuple[np.ndarray, np.ndarray] | None:
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        return None
    if first[2] < near and second[2] < near:
        return None
    start, end = first.copy(), second.copy()
    delta = second - first
    if first[2] < near:
        start = first + delta * ((near - first[2]) / delta[2])
    if second[2] < near:
        end = first + delta * ((near - first[2]) / delta[2])
    return start, end


def camera_corners(corners: np.ndarray, world_to_camera: np.ndarray) -> np.ndarray:
    transformed = (world_to_camera @ np.c_[corners, np.ones(8)].T).T[:, :3]
    if transformed.shape != (8, 3) or not np.isfinite(transformed).all():
        raise ValueError("non-finite camera-space cuboid")
    return transformed


def projected_segments(
    corners_camera: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
    near: float,
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    finite_front = np.isfinite(corners_camera).all(axis=1) & (corners_camera[:, 2] >= near)
    if np.count_nonzero(finite_front) < 2:
        return []
    segments = []
    for first_index, second_index in EDGES:
        clipped = clip_near(corners_camera[first_index], corners_camera[second_index], near)
        if clipped is None:
            continue
        image_points = []
        for point in clipped:
            projected = intrinsics @ point
            image_points.append(
                (int(round(projected[0] / projected[2])), int(round(projected[1] / projected[2])))
            )
        visible, first, second = cv2.clipLine((0, 0, width, height), *image_points)
        if visible:
            segments.append((first, second))
    return segments


def depth_visible_segments(
    corners_camera: np.ndarray,
    intrinsics: np.ndarray,
    depth_meters: np.ndarray,
    near: float,
    absolute_tolerance: float,
    relative_tolerance: float,
    min_visible_ratio: float,
    min_visible_samples: int,
) -> tuple[list[tuple[tuple[int, int], tuple[int, int]]], float, int]:
    """Return only cuboid edge runs supported by the paired sensor depth."""
    height, width = depth_meters.shape
    finite_front = np.isfinite(corners_camera).all(axis=1) & (corners_camera[:, 2] >= near)
    if np.count_nonzero(finite_front) < 2:
        return [], 0.0, 0
    runs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    visible_total = 0
    observed_total = 0
    for first_index, second_index in EDGES:
        clipped = clip_near(corners_camera[first_index], corners_camera[second_index], near)
        if clipped is None:
            continue
        start, end = clipped
        endpoints = []
        for point in (start, end):
            projected = intrinsics @ point
            endpoints.append(projected[:2] / projected[2])
        pixel_length = float(np.linalg.norm(endpoints[1] - endpoints[0]))
        count = min(2048, max(2, int(np.ceil(pixel_length)) + 1))
        alpha = np.linspace(0.0, 1.0, count)
        points = start[None, :] + alpha[:, None] * (end - start)[None, :]
        projected = (intrinsics @ points.T).T
        pixels = projected[:, :2] / projected[:, 2:3]
        xs = np.rint(pixels[:, 0]).astype(np.int64)
        ys = np.rint(pixels[:, 1]).astype(np.int64)
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        observed = np.zeros(count, dtype=np.float64)
        observed[inside] = depth_meters[ys[inside], xs[inside]]
        has_depth = inside & np.isfinite(observed) & (observed > 0)
        tolerance = np.maximum(absolute_tolerance, relative_tolerance * observed)
        visible = has_depth & (points[:, 2] <= observed + tolerance)
        observed_total += int(np.count_nonzero(has_depth))
        visible_total += int(np.count_nonzero(visible))
        run_start = None
        for index, is_visible in enumerate(visible):
            if is_visible and run_start is None:
                run_start = index
            if run_start is not None and (not is_visible or index == count - 1):
                run_end = index if is_visible and index == count - 1 else index - 1
                if run_end > run_start:
                    runs.append(
                        (
                            (int(xs[run_start]), int(ys[run_start])),
                            (int(xs[run_end]), int(ys[run_end])),
                        )
                    )
                run_start = None
    ratio = visible_total / observed_total if observed_total else 0.0
    if visible_total < min_visible_samples or ratio < min_visible_ratio:
        return [], ratio, visible_total
    return runs, ratio, visible_total
