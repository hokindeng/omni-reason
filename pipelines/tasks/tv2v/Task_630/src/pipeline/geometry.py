"""Calibrated sparse LiDAR rendering for Task 630."""

from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np


DYNAMIC_CATEGORIES = frozenset(
    {
        "ANIMAL", "ARTICULATED_BUS", "BICYCLE", "BICYCLIST", "BOX_TRUCK",
        "BUS", "DOG", "LARGE_VEHICLE", "MOTORCYCLE", "MOTORCYCLIST",
        "OFFICIAL_SIGNALER", "PEDESTRIAN", "RAILED_VEHICLE", "REGULAR_VEHICLE",
        "SCHOOL_BUS", "STROLLER", "TRUCK", "TRUCK_CAB", "VEHICULAR_TRAILER",
        "WHEELCHAIR", "WHEELED_DEVICE", "WHEELED_RIDER",
    }
)
MIN_DYNAMIC_SPEED_MPS = 0.5
MIN_DEPTH_M = 1.0
MAX_DEPTH_M = 80.0


def rotation(row: dict) -> np.ndarray:
    quaternion = np.array([row[key] for key in ("qw", "qx", "qy", "qz")], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def translation(row: dict) -> np.ndarray:
    return np.array([row[key] for key in ("tx_m", "ty_m", "tz_m")], dtype=np.float64)


def ego_to_city(points: np.ndarray, ego_pose: dict) -> np.ndarray:
    return points @ rotation(ego_pose).T + translation(ego_pose)


def city_to_sensor(points: np.ndarray, ego_pose: dict, sensor_pose: dict) -> np.ndarray:
    points_ego = (points - translation(ego_pose)) @ rotation(ego_pose)
    return (points_ego - translation(sensor_pose)) @ rotation(sensor_pose)


def project_points(points_camera: np.ndarray, intrinsics: dict) -> tuple[np.ndarray, np.ndarray]:
    """Project real camera-frame points onto AV2's undistorted imagery."""
    valid = np.isfinite(points_camera).all(axis=1) & (points_camera[:, 2] > 0.1)
    selected = points_camera[valid]
    normalized = selected[:, :2] / selected[:, 2:3]
    pixels = np.empty_like(normalized)
    pixels[:, 0] = float(intrinsics["fx_px"]) * normalized[:, 0] + float(intrinsics["cx_px"])
    pixels[:, 1] = float(intrinsics["fy_px"]) * normalized[:, 1] + float(intrinsics["cy_px"])
    return pixels, np.flatnonzero(valid)


def cuboid_point_mask(points_ego: np.ndarray, annotation: dict) -> np.ndarray:
    local = (points_ego - translation(annotation)) @ rotation(annotation)
    half = np.array(
        [annotation["length_m"], annotation["width_m"], annotation["height_m"]],
        dtype=np.float64,
    ) / 2.0
    return np.all(np.abs(local) <= half + 0.05, axis=1)


def center_city(annotation: dict, ego_pose: dict) -> np.ndarray:
    return translation(annotation) @ rotation(ego_pose).T + translation(ego_pose)


def dynamic_annotations(
    annotations: list[dict], tracks: dict[str, list[dict]], poses: dict[int, dict], timestamp_ns: int
) -> list[tuple[dict, np.ndarray]]:
    """Return moving official actors and causal city-frame velocity vectors."""
    dynamic = []
    for annotation in annotations:
        if annotation["category"] not in DYNAMIC_CATEGORIES:
            continue
        rows = tracks[annotation["track_uuid"]]
        current_index = next(
            (index for index, row in enumerate(rows) if int(row["timestamp_ns"]) == timestamp_ns),
            None,
        )
        if current_index is None or current_index == 0:
            continue
        previous = rows[current_index - 1]
        previous_timestamp = int(previous["timestamp_ns"])
        elapsed = (timestamp_ns - previous_timestamp) / 1_000_000_000
        if not 0 < elapsed <= 0.25 or previous_timestamp not in poses:
            continue
        current_city = center_city(annotation, poses[timestamp_ns])
        previous_city = center_city(previous, poses[previous_timestamp])
        velocity = (current_city - previous_city) / elapsed
        if float(np.linalg.norm(velocity)) >= MIN_DYNAMIC_SPEED_MPS:
            dynamic.append((annotation, velocity))
    return dynamic


def _depth_colors(depths: np.ndarray) -> np.ndarray:
    normalized = np.rint(
        np.clip((depths - MIN_DEPTH_M) / (MAX_DEPTH_M - MIN_DEPTH_M), 0.0, 1.0) * 255
    ).astype(np.uint8)
    return cv2.applyColorMap(normalized.reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)


def draw_legend_hud(image: np.ndarray) -> None:
    """Burn the target's visual encoding into a readable top HUD."""
    width = image.shape[1]
    bar_width = min(720, width - 48)
    panel_right = min(width - 18, 24 + bar_width + 370)
    panel = image[12:82, 18:panel_right].copy()
    panel[:] = 0
    image[12:82, 18:panel_right] = cv2.addWeighted(
        image[12:82, 18:panel_right], 0.18, panel, 0.82, 0
    )
    gradient = np.arange(256, dtype=np.uint8).reshape(1, -1)
    gradient = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
    gradient = cv2.resize(gradient, (bar_width, 18), interpolation=cv2.INTER_NEAREST)
    image[22:40, 24 : 24 + bar_width] = gradient
    cv2.rectangle(image, (18, 12), (panel_right, 82), (230, 230, 230), 1)
    for fraction, label in ((0.0, "1m"), (0.25, "21m"), (0.5, "41m"), (0.75, "60m"), (1.0, "80m+")):
        x = 24 + round(fraction * bar_width)
        cv2.putText(image, label, (max(20, x - 18), 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, "MOVING: MAGENTA HALO + CYAN ARROW", (24 + bar_width + 32, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "REAL RETURNS ONLY - NO DENSE FILL", (24 + bar_width + 32, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)


def render_lidar_geometry(
    points_lidar: np.ndarray,
    annotations: list[dict],
    tracks: dict[str, list[dict]],
    poses: dict[int, dict],
    lidar_timestamp_ns: int,
    image_pose: dict,
    camera_pose: dict,
    intrinsics: dict,
    width: int,
    height: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Render one sparse point-cloud frame, retaining only observed LiDAR returns."""
    # AV2 aggregates both physical lidars and motion-compensates every return into
    # the egovehicle frame at the sweep reference timestamp.
    points_ego = points_lidar
    dynamic = dynamic_annotations(annotations, tracks, poses, lidar_timestamp_ns)
    dynamic_mask = np.zeros(len(points_ego), dtype=bool)
    for annotation, _ in dynamic:
        dynamic_mask |= cuboid_point_mask(points_ego, annotation)

    points_city = ego_to_city(points_ego, poses[lidar_timestamp_ns])
    points_camera = city_to_sensor(points_city, image_pose, camera_pose)
    pixels, source_indices = project_points(points_camera, intrinsics)
    depths = points_camera[source_indices, 2]
    in_bounds = (
        (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        & (depths >= MIN_DEPTH_M) & (depths <= 200.0)
    )
    pixels = np.rint(pixels[in_bounds]).astype(np.int32)
    source_indices = source_indices[in_bounds]
    depths = depths[in_bounds]
    colors = _depth_colors(depths)
    output = np.zeros((height, width, 3), dtype=np.uint8)
    order = np.argsort(depths)[::-1]
    dynamic_projected = dynamic_mask[source_indices]
    for index in order:
        point = tuple(int(value) for value in pixels[index])
        color = tuple(int(value) for value in colors[index])
        if dynamic_projected[index]:
            cv2.circle(output, point, 4, (255, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(output, point, 2, color, -1, cv2.LINE_AA)
        else:
            cv2.circle(output, point, 2, color, -1, cv2.LINE_AA)

    arrows = 0
    for annotation, velocity in dynamic:
        start_city = center_city(annotation, poses[lidar_timestamp_ns])
        endpoints_camera = city_to_sensor(
            np.vstack([start_city, start_city + velocity * 0.5]), image_pose, camera_pose
        )
        projected, valid_indices = project_points(endpoints_camera, intrinsics)
        if len(valid_indices) != 2:
            continue
        start, end = [tuple(int(value) for value in np.rint(point)) for point in projected]
        if not (0 <= start[0] < width and 0 <= start[1] < height):
            continue
        if np.hypot(end[0] - start[0], end[1] - start[1]) < 4:
            continue
        cv2.arrowedLine(output, start, end, (255, 255, 0), 3, cv2.LINE_AA, tipLength=0.25)
        arrows += 1
    draw_legend_hud(output)
    return output, {
        "projected_points": int(len(pixels)),
        "dynamic_points": int(np.count_nonzero(dynamic_projected)),
        "dynamic_actors": int(len(dynamic)),
        "flow_arrows": arrows,
    }
