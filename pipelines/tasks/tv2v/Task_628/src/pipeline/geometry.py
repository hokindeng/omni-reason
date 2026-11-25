"""Project official AV2 ego-frame cuboids into a calibrated camera frame."""

from __future__ import annotations

import cv2
import numpy as np

EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
SIGNS = np.array(
    [(1, 1, 1), (1, -1, 1), (1, -1, -1), (1, 1, -1),
     (-1, 1, 1), (-1, -1, 1), (-1, -1, -1), (-1, 1, -1)],
    dtype=np.float64,
)
CATEGORIES = (
    "ANIMAL", "ARTICULATED_BUS", "BICYCLE", "BICYCLIST", "BOLLARD",
    "BOX_TRUCK", "BUS", "CONSTRUCTION_BARREL", "CONSTRUCTION_CONE", "DOG",
    "LARGE_VEHICLE", "MESSAGE_BOARD_TRAILER", "MOBILE_PEDESTRIAN_CROSSING_SIGN",
    "MOTORCYCLE", "MOTORCYCLIST", "OFFICIAL_SIGNALER", "PEDESTRIAN",
    "RAILED_VEHICLE", "REGULAR_VEHICLE", "SCHOOL_BUS", "SIGN", "STOP_SIGN",
    "STROLLER", "TRAFFIC_LIGHT_TRAILER", "TRUCK", "TRUCK_CAB",
    "VEHICULAR_TRAILER", "WHEELCHAIR", "WHEELED_DEVICE", "WHEELED_RIDER",
)
CATEGORY_RGB_HEX = {
    "ANIMAL": "#FF1919", "ARTICULATED_BUS": "#FF4719",
    "BICYCLE": "#FF7519", "BICYCLIST": "#FFA319", "BOLLARD": "#FFD119",
    "BOX_TRUCK": "#FFFF19", "BUS": "#D1FF19", "CONSTRUCTION_BARREL": "#A3FF19",
    "CONSTRUCTION_CONE": "#75FF19", "DOG": "#47FF19", "LARGE_VEHICLE": "#19FF19",
    "MESSAGE_BOARD_TRAILER": "#19FF47", "MOBILE_PEDESTRIAN_CROSSING_SIGN": "#19FF75",
    "MOTORCYCLE": "#19FFA3", "MOTORCYCLIST": "#19FFD1", "OFFICIAL_SIGNALER": "#19FFFF",
    "PEDESTRIAN": "#19D1FF", "RAILED_VEHICLE": "#19A3FF", "REGULAR_VEHICLE": "#1975FF",
    "SCHOOL_BUS": "#1947FF", "SIGN": "#1919FF", "STOP_SIGN": "#4719FF",
    "STROLLER": "#7519FF", "TRAFFIC_LIGHT_TRAILER": "#A319FF", "TRUCK": "#D119FF",
    "TRUCK_CAB": "#FF19FF", "VEHICULAR_TRAILER": "#FF19D1", "WHEELCHAIR": "#FF19A3",
    "WHEELED_DEVICE": "#FF1975", "WHEELED_RIDER": "#FF1947",
}
CATEGORY_COLOR_LEGEND = "; ".join(
    f"{category}={CATEGORY_RGB_HEX[category]}" for category in CATEGORIES
)


def category_bgr(category: str) -> tuple[int, int, int]:
    value = CATEGORY_RGB_HEX[category]
    red, green, blue = (int(value[index:index + 2], 16) for index in (1, 3, 5))
    return blue, green, red


def rotation(row: dict) -> np.ndarray:
    q = np.array([row[k] for k in ("qw", "qx", "qy", "qz")], dtype=np.float64)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def translation(row: dict) -> np.ndarray:
    return np.array([row[k] for k in ("tx_m", "ty_m", "tz_m")], dtype=np.float64)


def cuboid_camera_vertices(
    annotation: dict, lidar_pose: dict, image_pose: dict, sensor_pose: dict
) -> np.ndarray:
    """Object → lidar ego → city → camera-time ego → camera."""
    dimensions = np.array(
        [annotation[k] for k in ("length_m", "width_m", "height_m")],
        dtype=np.float64,
    )
    vertices_lidar_ego = (SIGNS * dimensions / 2) @ rotation(annotation).T + translation(annotation)
    vertices_city = vertices_lidar_ego @ rotation(lidar_pose).T + translation(lidar_pose)
    vertices_image_ego = (vertices_city - translation(image_pose)) @ rotation(image_pose)
    return (vertices_image_ego - translation(sensor_pose)) @ rotation(sensor_pose)


def visible_segments(
    vertices_cam: np.ndarray, intrinsics: dict, width: int, height: int, near_m: float = 0.1
) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Clip every cuboid edge at the near plane and image boundary."""
    segments = []
    for i, j in EDGES:
        first, second = vertices_cam[i].copy(), vertices_cam[j].copy()
        if not np.isfinite(first).all() or not np.isfinite(second).all():
            continue
        if first[2] < near_m and second[2] < near_m:
            continue
        if first[2] < near_m:
            first += (second - first) * ((near_m - first[2]) / (second[2] - first[2]))
        elif second[2] < near_m:
            second += (first - second) * ((near_m - second[2]) / (first[2] - second[2]))
        points = []
        for x, y, z in (first, second):
            points.append((round(intrinsics["fx_px"] * x / z + intrinsics["cx_px"]),
                           round(intrinsics["fy_px"] * y / z + intrinsics["cy_px"])))
        hit, start, end = cv2.clipLine((0, 0, width, height), points[0], points[1])
        if hit:
            segments.append((start, end))
    return segments


def draw_cuboids(
    frame: np.ndarray, annotations: list[dict], lidar_pose: dict,
    image_pose: dict, sensor_pose: dict, intrinsics: dict,
) -> tuple[np.ndarray, int]:
    target = frame.copy()
    visible = 0
    height, width = frame.shape[:2]
    for annotation in annotations:
        vertices = cuboid_camera_vertices(annotation, lidar_pose, image_pose, sensor_pose)
        segments = visible_segments(vertices, intrinsics, width, height)
        if not segments:
            continue
        visible += 1
        color = category_bgr(annotation["category"])
        for first, second in segments:
            cv2.line(target, first, second, color, 2, cv2.LINE_AA)
    return target, visible
