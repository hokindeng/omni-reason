"""Render AV2 static-map Reference and synchronized dynamics in one fixed BEV frame."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

BEV_SIZE = 512
METERS_PER_PIXEL = 0.25
ORIGIN_PIXEL = (256, 256)
EGO_LENGTH_M = 4.8
EGO_WIDTH_M = 2.0

CATEGORIES = (
    "ANIMAL", "ARTICULATED_BUS", "BICYCLE", "BICYCLIST", "BOLLARD", "BOX_TRUCK",
    "BUS", "CONSTRUCTION_BARREL", "CONSTRUCTION_CONE", "DOG", "LARGE_VEHICLE",
    "MESSAGE_BOARD_TRAILER", "MOBILE_PEDESTRIAN_CROSSING_SIGN", "MOTORCYCLE",
    "MOTORCYCLIST", "OFFICIAL_SIGNALER", "PEDESTRIAN", "RAILED_VEHICLE",
    "REGULAR_VEHICLE", "SCHOOL_BUS", "SIGN", "STOP_SIGN", "STROLLER",
    "TRAFFIC_LIGHT_TRAILER", "TRUCK", "TRUCK_CAB", "VEHICULAR_TRAILER", "WHEELCHAIR",
    "WHEELED_DEVICE", "WHEELED_RIDER",
)
CATEGORY_RGB_HEX = {
    category: "#" + "".join(
        f"{value:02X}"
        for value in cv2.cvtColor(
            np.uint8([[[round(index * 179 / len(CATEGORIES)), 220, 255]]]),
            cv2.COLOR_HSV2RGB,
        )[0, 0]
    )
    for index, category in enumerate(CATEGORIES)
}


def rotation(row: dict) -> np.ndarray:
    q = np.array([row[key] for key in ("qw", "qx", "qy", "qz")], dtype=np.float64)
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
    return np.array([row[key] for key in ("tx_m", "ty_m", "tz_m")], dtype=np.float64)


def city_to_reference(points: np.ndarray, reference_pose: dict) -> np.ndarray:
    return (points - translation(reference_pose)) @ rotation(reference_pose)


def to_pixels(points_reference: np.ndarray) -> np.ndarray:
    columns = ORIGIN_PIXEL[0] - points_reference[:, 1] / METERS_PER_PIXEL
    rows = ORIGIN_PIXEL[1] - points_reference[:, 0] / METERS_PER_PIXEL
    return np.rint(np.column_stack((columns, rows))).astype(np.int32)


def _points(values: list[dict]) -> np.ndarray:
    return np.array(
        [[item["x"], item["y"], item.get("z", 0.0)] for item in values],
        dtype=np.float64,
    )


def load_map(map_dir: Path) -> dict:
    paths = sorted(map_dir.glob("log_map_archive_*.json"))
    if len(paths) != 1:
        raise ValueError(f"expected one AV2 vector map in {map_dir}, found {len(paths)}")
    return json.loads(paths[0].read_text(encoding="utf-8"))


def _near_view(points: np.ndarray) -> bool:
    return bool(
        points.size
        and points[:, 0].max() >= -64
        and points[:, 0].min() <= 64
        and points[:, 1].max() >= -64
        and points[:, 1].min() <= 64
    )


def _resample(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == 1:
        return np.repeat(points, count, axis=0)
    distances = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(distances)))
    if cumulative[-1] == 0:
        return np.repeat(points[:1], count, axis=0)
    positions = np.linspace(0.0, cumulative[-1], count)
    return np.column_stack(
        [np.interp(positions, cumulative, points[:, axis]) for axis in range(3)]
    )


def lane_centerline(lane: dict) -> np.ndarray:
    left = _points(lane["left_lane_boundary"])
    right = _points(lane["right_lane_boundary"])
    count = max(len(left), len(right), 2)
    return (_resample(left, count) + _resample(right, count)) / 2.0


def render_map_reference(
    static_map: dict, reference_pose: dict, *, show_anchor: bool = True
) -> np.ndarray:
    """Render static geometry, optionally marking the midpoint ego pose."""
    frame = np.full((BEV_SIZE, BEV_SIZE, 3), (18, 22, 27), dtype=np.uint8)
    for value in static_map["drivable_areas"].values():
        points = city_to_reference(_points(value["area_boundary"]), reference_pose)
        if _near_view(points):
            cv2.fillPoly(frame, [to_pixels(points)], (48, 58, 66), lineType=cv2.LINE_AA)
    for value in static_map["pedestrian_crossings"].values():
        polygon = value["edge1"] + list(reversed(value["edge2"]))
        points = city_to_reference(_points(polygon), reference_pose)
        if _near_view(points):
            cv2.fillPoly(frame, [to_pixels(points)], (88, 68, 45), lineType=cv2.LINE_AA)
    for value in static_map["lane_segments"].values():
        for key in ("left_lane_boundary", "right_lane_boundary"):
            points = city_to_reference(_points(value[key]), reference_pose)
            if _near_view(points):
                cv2.polylines(frame, [to_pixels(points)], False, (170, 178, 182), 1, cv2.LINE_AA)
        center = city_to_reference(lane_centerline(value), reference_pose)
        if _near_view(center):
            color = (120, 185, 230) if value.get("is_intersection") else (105, 125, 140)
            cv2.polylines(frame, [to_pixels(center)], False, color, 1, cv2.LINE_AA)
    for distance in range(-60, 61, 10):
        points = np.array([[distance, -64, 0], [distance, 64, 0]], dtype=np.float64)
        cv2.line(frame, *to_pixels(points), (37, 43, 49), 1, cv2.LINE_AA)
    for lateral in range(-60, 61, 10):
        points = np.array([[-64, lateral, 0], [64, lateral, 0]], dtype=np.float64)
        cv2.line(frame, *to_pixels(points), (37, 43, 49), 1, cv2.LINE_AA)
    if show_anchor:
        cv2.circle(frame, ORIGIN_PIXEL, 4, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.arrowedLine(
            frame,
            ORIGIN_PIXEL,
            (ORIGIN_PIXEL[0], ORIGIN_PIXEL[1] - 14),
            (245, 245, 245),
            2,
            cv2.LINE_AA,
            tipLength=0.25,
        )
    return frame


def _box_city(
    center_ego: np.ndarray,
    length: float,
    width: float,
    object_rotation: np.ndarray,
    pose: dict,
) -> np.ndarray:
    local = np.array(
        [
            [length / 2, width / 2, 0],
            [length / 2, -width / 2, 0],
            [-length / 2, -width / 2, 0],
            [-length / 2, width / 2, 0],
        ]
    )
    ego = local @ object_rotation.T + center_ego
    return ego @ rotation(pose).T + translation(pose)


def ego_geometry(pose: dict, reference_pose: dict) -> tuple[np.ndarray, np.ndarray]:
    city = _box_city(np.zeros(3), EGO_LENGTH_M, EGO_WIDTH_M, np.eye(3), pose)
    center = city_to_reference(translation(pose)[None, :], reference_pose)[0]
    heading_city = np.array([[3.5, 0, 0]]) @ rotation(pose).T + translation(pose)
    heading = city_to_reference(heading_city, reference_pose)[0]
    return city_to_reference(city, reference_pose), np.vstack((center, heading))


def actor_geometry(
    annotation: dict, pose: dict, reference_pose: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center_ego = translation(annotation)
    city = _box_city(
        center_ego,
        float(annotation["length_m"]),
        float(annotation["width_m"]),
        rotation(annotation),
        pose,
    )
    center_city = center_ego @ rotation(pose).T + translation(pose)
    heading_ego = (
        np.array([[float(annotation["length_m"]) * 0.7, 0, 0]])
        @ rotation(annotation).T
        + center_ego
    )
    heading_city = heading_ego @ rotation(pose).T + translation(pose)
    return (
        city_to_reference(city, reference_pose),
        city_to_reference(center_city[None, :], reference_pose)[0],
        city_to_reference(heading_city, reference_pose)[0],
    )


def category_bgr(category: str) -> tuple[int, int, int]:
    value = CATEGORY_RGB_HEX.get(category, "#FFFFFF")
    red, green, blue = (int(value[index : index + 2], 16) for index in (1, 3, 5))
    return blue, green, red


def render_dynamic_frame(
    static_background: np.ndarray,
    pose: dict,
    annotations: list[dict],
    reference_pose: dict,
    trails: dict[str, list[np.ndarray]],
    ego_trail: list[np.ndarray],
) -> tuple[np.ndarray, int]:
    frame = static_background.copy()
    ego_box, ego_heading = ego_geometry(pose, reference_pose)
    ego_trail.append(ego_heading[0])
    if len(ego_trail) > 1:
        cv2.polylines(
            frame,
            [to_pixels(np.array(ego_trail))],
            False,
            (255, 220, 40),
            2,
            cv2.LINE_AA,
        )
    cv2.fillPoly(frame, [to_pixels(ego_box)], (255, 220, 40), lineType=cv2.LINE_AA)
    cv2.arrowedLine(
        frame,
        *to_pixels(ego_heading),
        (245, 245, 245),
        2,
        cv2.LINE_AA,
        tipLength=0.25,
    )
    visible = 0
    for annotation in sorted(annotations, key=lambda item: str(item["track_uuid"])):
        box, center, heading = actor_geometry(annotation, pose, reference_pose)
        track = str(annotation["track_uuid"])
        trails.setdefault(track, []).append(center)
        color = category_bgr(str(annotation["category"]))
        if len(trails[track]) > 1:
            cv2.polylines(
                frame,
                [to_pixels(np.array(trails[track]))],
                False,
                color,
                1,
                cv2.LINE_AA,
            )
        if not _near_view(box):
            continue
        visible += 1
        cv2.fillPoly(frame, [to_pixels(box)], color, lineType=cv2.LINE_AA)
        cv2.arrowedLine(
            frame,
            *to_pixels(np.vstack((center, heading))),
            (245, 245, 245),
            1,
            cv2.LINE_AA,
            tipLength=0.25,
        )
    return frame, visible
