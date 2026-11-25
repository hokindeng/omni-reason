from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .config import MIN_DEPTH_METRES

BOX_EDGES = (
    (0, 1),
    (1, 3),
    (3, 2),
    (2, 0),
    (4, 5),
    (5, 7),
    (7, 6),
    (6, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


@dataclass(frozen=True)
class Projection:
    polygon: tuple[tuple[float, float], ...]
    edges: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    center: tuple[float, float] | None
    area: float
    depth: float


def world_to_camera(points: np.ndarray, pose: dict[str, object]) -> np.ndarray:
    heading = pose["heading"]
    position = pose["position"]
    if not isinstance(heading, dict) or not isinstance(position, dict):
        raise ValueError("camera pose must contain heading and position objects")
    rotation = Rotation.from_quat(
        [heading["x"], heading["y"], heading["z"], heading["w"]]
    ).as_matrix()
    origin = np.asarray([position["x"], position["y"], position["z"]], dtype=np.float64)
    return (rotation.T @ (points - origin).T).T


def cuboid_corners(row: object) -> np.ndarray:
    dx, dy, dz = (
        float(row["dimensions.x"]),
        float(row["dimensions.y"]),
        float(row["dimensions.z"]),
    )
    local = np.asarray(
        [
            [sx * dx / 2, sy * dy / 2, sz * dz / 2]
            for sz in (-1, 1)
            for sy in (-1, 1)
            for sx in (-1, 1)
        ],
        dtype=np.float64,
    )
    yaw = float(row["yaw"])
    rotation = np.asarray(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    center = np.asarray(
        [row["position.x"], row["position.y"], row["position.z"]], dtype=np.float64
    )
    return local @ rotation.T + center


def _project(points: np.ndarray, intrinsics: dict[str, float]) -> np.ndarray:
    return np.column_stack(
        (
            intrinsics["fx"] * points[:, 0] / points[:, 2] + intrinsics["cx"],
            intrinsics["fy"] * points[:, 1] / points[:, 2] + intrinsics["cy"],
        )
    )


def _convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    unique = sorted(set(points))
    if len(unique) <= 2:
        return unique

    def cross(
        o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
    ) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _clip_polygon(
    polygon: list[tuple[float, float]], width: int, height: int
) -> list[tuple[float, float]]:
    bounds = (
        (
            lambda p: p[0] >= 0.0,
            lambda a, b: (0.0, a[1] + (b[1] - a[1]) * (-a[0]) / (b[0] - a[0])),
        ),
        (
            lambda p: p[0] <= width - 1.0,
            lambda a, b: (
                width - 1.0,
                a[1] + (b[1] - a[1]) * (width - 1.0 - a[0]) / (b[0] - a[0]),
            ),
        ),
        (
            lambda p: p[1] >= 0.0,
            lambda a, b: (a[0] + (b[0] - a[0]) * (-a[1]) / (b[1] - a[1]), 0.0),
        ),
        (
            lambda p: p[1] <= height - 1.0,
            lambda a, b: (
                a[0] + (b[0] - a[0]) * (height - 1.0 - a[1]) / (b[1] - a[1]),
                height - 1.0,
            ),
        ),
    )
    output = polygon
    for inside, intersection in bounds:
        if not output:
            break
        source = output
        output = []
        previous = source[-1]
        previous_inside = inside(previous)
        for current in source:
            current_inside = inside(current)
            if current_inside != previous_inside:
                output.append(intersection(previous, current))
            if current_inside:
                output.append(current)
            previous, previous_inside = current, current_inside
    return output


def _polygon_area(points: list[tuple[float, float]]) -> float:
    return (
        abs(
            sum(
                x1 * y2 - x2 * y1
                for (x1, y1), (x2, y2) in zip(
                    points, points[1:] + points[:1], strict=True
                )
            )
        )
        / 2.0
        if len(points) >= 3
        else 0.0
    )


def project_cuboid(
    row: object,
    pose: dict[str, object],
    intrinsics: dict[str, float],
    *,
    width: int,
    height: int,
) -> Projection | None:
    world = cuboid_corners(row)
    camera = world_to_camera(world, pose)
    projected_points: list[tuple[float, float]] = []
    for point in camera:
        if point[2] >= MIN_DEPTH_METRES:
            uv = _project(point.reshape(1, 3), intrinsics)[0]
            projected_points.append((float(uv[0]), float(uv[1])))
    clipped_edges: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for start_index, stop_index in BOX_EDGES:
        start, stop = camera[start_index].copy(), camera[stop_index].copy()
        if start[2] < MIN_DEPTH_METRES and stop[2] < MIN_DEPTH_METRES:
            continue
        if start[2] < MIN_DEPTH_METRES:
            start += (stop - start) * (
                (MIN_DEPTH_METRES - start[2]) / (stop[2] - start[2])
            )
        if stop[2] < MIN_DEPTH_METRES:
            stop += (start - stop) * (
                (MIN_DEPTH_METRES - stop[2]) / (start[2] - stop[2])
            )
        pair = _project(np.vstack((start, stop)), intrinsics)
        a = (float(pair[0, 0]), float(pair[0, 1]))
        b = (float(pair[1, 0]), float(pair[1, 1]))
        projected_points.extend((a, b))
        clipped_edges.append((a, b))
    if len(projected_points) < 3:
        return None
    polygon = _clip_polygon(_convex_hull(projected_points), width, height)
    area = _polygon_area(polygon)
    if area <= 0.0:
        return None
    center_world = np.asarray(
        [[row["position.x"], row["position.y"], row["position.z"]]], dtype=np.float64
    )
    center_camera = world_to_camera(center_world, pose)[0]
    center = None
    if center_camera[2] >= MIN_DEPTH_METRES:
        uv = _project(center_camera.reshape(1, 3), intrinsics)[0]
        if 0 <= uv[0] < width and 0 <= uv[1] < height:
            center = (float(uv[0]), float(uv[1]))
    safe_edges = tuple(
        (
            (min(max(a[0], 0.0), width - 1.0), min(max(a[1], 0.0), height - 1.0)),
            (min(max(b[0], 0.0), width - 1.0), min(max(b[1], 0.0), height - 1.0)),
        )
        for a, b in clipped_edges
    )
    return Projection(tuple(polygon), safe_edges, center, area, float(center_camera[2]))


def project_center(
    center_world: np.ndarray,
    pose: dict[str, object],
    intrinsics: dict[str, float],
    *,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    camera = world_to_camera(center_world.reshape(1, 3), pose)[0]
    if camera[2] < MIN_DEPTH_METRES:
        return None
    uv = _project(camera.reshape(1, 3), intrinsics)[0]
    if 0 <= uv[0] < width and 0 <= uv[1] < height:
        return float(uv[0]), float(uv[1])
    return None
