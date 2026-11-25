"""Projected wireframe and speed/state label rendering."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import (
    LABEL_BACKGROUND_RGB,
    LABEL_BORDER_RGB,
    LABEL_PADDING,
    LABEL_TEXT_GAP,
    LABEL_TEXT_RGB,
    MAX_RENDER_DISTANCE_METERS,
    NEAR_PLANE_METERS,
    PROJECTED_OVERLAP_SUPPRESSION_RATIO,
    SPEED_FONT_SCALE,
    SPEED_FONT_THICKNESS,
    STATE_FONT_SCALE,
    STATE_FONT_THICKNESS,
    STOPPED_THRESHOLD_MPS,
    WIREFRAME_RGB,
    WIREFRAME_WIDTH,
)
from .geometry import ProjectedBox, box_corners_global, global_to_camera, project_box
from .source import VehicleState


@dataclass(frozen=True)
class RenderStats:
    supported_vehicles: int
    visible_vehicles: int
    distance_filtered_vehicles: int
    overlap_filtered_vehicles: int
    stopped_vehicles: int
    moving_vehicles: int
    overlay_pixels: int


@dataclass(frozen=True)
class ProjectedVehicle:
    state: VehicleState
    projected: ProjectedBox
    camera_distance: float
    hull: np.ndarray


def speed_kmh_integer(speed_mps: float) -> int:
    if not math.isfinite(speed_mps) or speed_mps < 0:
        raise ValueError("speed must be finite and non-negative")
    return int(math.floor(speed_mps * 3.6 + 0.5))


def motion_state(speed_mps: float) -> str:
    return "STOPPED" if speed_mps < STOPPED_THRESHOLD_MPS else "MOVING"


def projected_convex_hull(projected: ProjectedBox) -> np.ndarray:
    """Return the clipped wireframe's deterministic convex image-space hull."""
    points = np.asarray(
        [point for segment in projected.segments for point in segment],
        dtype=np.float32,
    )
    if len(points) < 3:
        return points
    return cv2.convexHull(points).reshape(-1, 2)


def projected_overlap_ratio(first_hull: np.ndarray, second_hull: np.ndarray) -> float:
    """Intersection area divided by the smaller projected hull area."""
    if len(first_hull) < 3 or len(second_hull) < 3:
        return 0.0
    first = np.asarray(first_hull, dtype=np.float32)
    second = np.asarray(second_hull, dtype=np.float32)
    first_area = abs(float(cv2.contourArea(first)))
    second_area = abs(float(cv2.contourArea(second)))
    smaller_area = min(first_area, second_area)
    if smaller_area <= 0.0:
        return 0.0
    intersection_area, _ = cv2.intersectConvexConvex(first, second)
    return max(0.0, float(intersection_area)) / smaller_area


def suppress_overlapping_vehicles(
    candidates: list[ProjectedVehicle],
) -> tuple[list[ProjectedVehicle], int]:
    """Keep the nearest candidate when projected hulls overlap by at least 15%."""
    kept: list[ProjectedVehicle] = []
    suppressed = 0
    for candidate in sorted(
        candidates,
        key=lambda item: (item.camera_distance, item.state.instance_token),
    ):
        if any(
            projected_overlap_ratio(candidate.hull, prior.hull)
            >= PROJECTED_OVERLAP_SUPPRESSION_RATIO
            for prior in kept
        ):
            suppressed += 1
            continue
        kept.append(candidate)
    return kept, suppressed


def _intersection_area(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> int:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    if right < left or bottom < top:
        return 0
    return (right - left + 1) * (bottom - top + 1)


def choose_label_rectangle(
    bounds: tuple[float, float, float, float],
    label_width: int,
    label_height: int,
    image_width: int,
    image_height: int,
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Choose a deterministic in-frame label rectangle with collision avoidance."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if label_width <= 0 or label_height <= 0:
        raise ValueError("label dimensions must be positive")

    effective_width = min(label_width, image_width)
    effective_height = min(label_height, image_height)
    max_left = image_width - effective_width
    max_top = image_height - effective_height

    x_origins = [
        int(round(bounds[0])),
        int(round(bounds[2])) - effective_width + 1,
        int(round((bounds[0] + bounds[2] - effective_width + 1) / 2)),
    ]
    horizontal_step = effective_width + 2
    for multiplier in range(1, image_width // horizontal_step + 2):
        x_origins.extend(
            [
                int(round(bounds[0])) - multiplier * horizontal_step,
                int(round(bounds[0])) + multiplier * horizontal_step,
            ]
        )

    vertical_step = effective_height + 2
    above = int(round(bounds[1])) - effective_height - 2
    below = int(round(bounds[3])) + 2
    y_origins: list[int] = []
    for level in range(image_height // vertical_step + 2):
        y_origins.append(above - level * vertical_step)
    for level in range(image_height // vertical_step + 2):
        y_origins.append(below + level * vertical_step)

    candidates: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for left_origin in x_origins:
        left = min(max(0, left_origin), max_left)
        for top_origin in y_origins:
            top = min(max(0, top_origin), max_top)
            candidate = (
                left,
                top,
                left + effective_width - 1,
                top + effective_height - 1,
            )
            if candidate not in seen:
                candidates.append(candidate)
                seen.add(candidate)

    for candidate in candidates:
        if all(_intersection_area(candidate, prior) == 0 for prior in occupied):
            return candidate
    return min(
        candidates,
        key=lambda candidate: sum(
            _intersection_area(candidate, prior) for prior in occupied
        ),
    )


def _draw_label(
    image: np.ndarray,
    mask: np.ndarray,
    speed_kmh: int,
    state_label: str,
    bounds: tuple[float, float, float, float],
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    font = cv2.FONT_HERSHEY_SIMPLEX
    speed_text = f"{speed_kmh} km/h"
    (speed_width, speed_height), speed_baseline = cv2.getTextSize(
        speed_text, font, SPEED_FONT_SCALE, SPEED_FONT_THICKNESS
    )
    (state_width, state_height), state_baseline = cv2.getTextSize(
        state_label, font, STATE_FONT_SCALE, STATE_FONT_THICKNESS
    )
    text_height = max(speed_height, state_height)
    baseline = max(speed_baseline, state_baseline)
    label_width = speed_width + LABEL_TEXT_GAP + state_width + 2 * LABEL_PADDING
    label_height = text_height + baseline + 2 * LABEL_PADDING
    left, top, right, bottom = choose_label_rectangle(
        bounds,
        label_width,
        label_height,
        image.shape[1],
        image.shape[0],
        occupied,
    )
    cv2.rectangle(image, (left, top), (right, bottom), LABEL_BACKGROUND_RGB, -1)
    cv2.rectangle(image, (left, top), (right, bottom), LABEL_BORDER_RGB, 1)
    cv2.rectangle(mask, (left, top), (right, bottom), 255, -1)
    baseline_y = top + LABEL_PADDING + text_height
    speed_origin = (left + LABEL_PADDING, baseline_y)
    state_origin = (
        left + LABEL_PADDING + speed_width + LABEL_TEXT_GAP,
        baseline_y,
    )
    cv2.putText(
        image,
        speed_text,
        speed_origin,
        font,
        SPEED_FONT_SCALE,
        LABEL_TEXT_RGB,
        SPEED_FONT_THICKNESS,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        state_label,
        state_origin,
        font,
        STATE_FONT_SCALE,
        LABEL_TEXT_RGB,
        STATE_FONT_THICKNESS,
        cv2.LINE_AA,
    )
    cv2.putText(
        mask,
        speed_text,
        speed_origin,
        font,
        SPEED_FONT_SCALE,
        255,
        SPEED_FONT_THICKNESS,
        cv2.LINE_AA,
    )
    cv2.putText(
        mask,
        state_label,
        state_origin,
        font,
        STATE_FONT_SCALE,
        255,
        STATE_FONT_THICKNESS,
        cv2.LINE_AA,
    )
    return left, top, right, bottom


def render_frame(
    source_rgb: np.ndarray,
    states: list[VehicleState],
    ego_pose: dict,
    calibrated_sensor: dict,
) -> tuple[np.ndarray, np.ndarray, RenderStats]:
    if source_rgb.ndim != 3 or source_rgb.shape[2] != 3 or source_rgb.dtype != np.uint8:
        raise ValueError("source frame must be uint8 RGB")
    target = source_rgb.copy()
    mask = np.zeros(source_rgb.shape[:2], dtype=np.uint8)
    intrinsic = np.asarray(calibrated_sensor["camera_intrinsic"], dtype=np.float64)
    distance_filtered = stopped = moving = 0
    projected_candidates: list[ProjectedVehicle] = []
    occupied_labels: list[tuple[int, int, int, int]] = []
    for state in states:
        corners_global = box_corners_global(
            state.translation, state.size_wlh, state.rotation_wxyz
        )
        corners_camera = global_to_camera(
            corners_global,
            np.asarray(ego_pose["translation"], dtype=np.float64),
            np.asarray(ego_pose["rotation"], dtype=np.float64),
            np.asarray(calibrated_sensor["translation"], dtype=np.float64),
            np.asarray(calibrated_sensor["rotation"], dtype=np.float64),
        )
        projected = project_box(
            corners_camera,
            intrinsic,
            source_rgb.shape[1],
            source_rgb.shape[0],
            NEAR_PLANE_METERS,
        )
        if projected is None:
            continue
        camera_distance = float(np.linalg.norm(corners_camera.mean(axis=0)))
        if camera_distance > MAX_RENDER_DISTANCE_METERS:
            distance_filtered += 1
            continue
        projected_candidates.append(
            ProjectedVehicle(
                state=state,
                projected=projected,
                camera_distance=camera_distance,
                hull=projected_convex_hull(projected),
            )
        )
    kept_candidates, overlap_filtered = suppress_overlapping_vehicles(
        projected_candidates
    )
    for candidate in sorted(
        kept_candidates, key=lambda item: item.state.instance_token
    ):
        state = candidate.state
        projected = candidate.projected
        state_label = motion_state(state.speed_mps)
        if state_label == "STOPPED":
            stopped += 1
        else:
            moving += 1
        for first, second in projected.segments:
            first_pixel = (int(round(first[0])), int(round(first[1])))
            second_pixel = (int(round(second[0])), int(round(second[1])))
            cv2.line(
                target,
                first_pixel,
                second_pixel,
                WIREFRAME_RGB,
                WIREFRAME_WIDTH,
                cv2.LINE_AA,
            )
            cv2.line(
                mask,
                first_pixel,
                second_pixel,
                255,
                WIREFRAME_WIDTH,
                cv2.LINE_AA,
            )
        occupied_labels.append(
            _draw_label(
                target,
                mask,
                speed_kmh_integer(state.speed_mps),
                state_label,
                projected.bounds,
                occupied_labels,
            )
        )
    changed = np.any(target != source_rgb, axis=2)
    if np.any(changed & (mask == 0)):
        raise AssertionError("renderer changed a pixel outside the overlay mask")
    return target, mask, RenderStats(
        supported_vehicles=len(states),
        visible_vehicles=len(kept_candidates),
        distance_filtered_vehicles=distance_filtered,
        overlap_filtered_vehicles=overlap_filtered,
        stopped_vehicles=stopped,
        moving_vehicles=moving,
        overlay_pixels=int(np.count_nonzero(mask)),
    )
