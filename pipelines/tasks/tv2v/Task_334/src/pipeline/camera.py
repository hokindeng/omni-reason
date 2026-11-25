"""Camera-trajectory interpretation and per-sample target descriptions."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .candidates import Candidate, ShotSegment
from .config import (
    FPS,
    INPUT_HIGH_VISIBLE_MOTION_P75,
    LIMITED_RANGE_BLACK_Y,
    MAX_CENTER_DRIFT,
    MAX_ELEVATION_PERCENTILE,
    MAX_HORIZONTAL_CENTER_OFFSET,
    MAX_SUBJECT_HEIGHT_RATIO,
    MAX_VERTICAL_CENTER,
    MIN_DETECTION_RATE,
    MIN_HORIZONTAL_SAFE_MARGIN,
    MIN_SUBJECT_HEIGHT_RATIO,
    MIN_VERTICAL_CENTER,
    MIN_VERTICAL_SAFE_MARGIN,
    MIN_FULL_FRAME_LIMITED_Y_MEAN,
    MIN_PERFORMER_ROI_LIMITED_Y_MEAN,
    MIN_TARGET_INPUT_MOTION_RATIO,
    MIN_VISIBLE_MOTION_P75,
    NUM_FRAMES,
    PERSON_DETECTOR_NAME,
    PERSON_DETECTOR_SHA256,
    PROMPT_CONSTRAINTS,
)

NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def load_extrinsics(path: Path) -> dict[str, dict[str, str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or len(value) != NUM_FRAMES:
        raise ValueError(f"camera extrinsics must contain {NUM_FRAMES} frames: {path}")
    expected_frames = {f"frame{index}" for index in range(NUM_FRAMES)}
    if set(value) != expected_frames:
        raise ValueError("camera extrinsics frame keys are incomplete or non-canonical")
    return value


def _matrix(value: str) -> tuple[tuple[float, ...], ...]:
    numbers = tuple(float(item) for item in NUMBER.findall(value))
    if len(numbers) != 16:
        raise ValueError("camera pose must contain one 4x4 matrix")
    return tuple(tuple(numbers[row * 4 : (row + 1) * 4]) for row in range(4))


def _pose(
    extrinsics: dict[str, dict[str, str]], frame: int, camera: str
) -> tuple[tuple[float, ...], ...]:
    try:
        return _matrix(extrinsics[f"frame{frame}"][camera])
    except KeyError as error:
        raise ValueError(
            f"missing camera pose for frame {frame}, camera {camera}"
        ) from error


def _translation(matrix: tuple[tuple[float, ...], ...]) -> tuple[float, float, float]:
    return matrix[3][0], matrix[3][1], matrix[3][2]


def camera_position(
    extrinsics: dict[str, dict[str, str]], frame: int, camera: str
) -> tuple[float, float, float]:
    """Return the pinned UE5 camera position; the third axis is vertical."""

    return _translation(_pose(extrinsics, frame, camera))


def _rotation_angle_degrees(
    start: tuple[tuple[float, ...], ...], end: tuple[tuple[float, ...], ...]
) -> float:
    trace = 0.0
    for row in range(3):
        for column in range(3):
            trace += start[row][column] * end[row][column]
    cosine = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
    return math.degrees(math.acos(cosine))


def _local_displacement(
    start: tuple[tuple[float, ...], ...], end: tuple[tuple[float, ...], ...]
) -> tuple[float, float, float]:
    start_position = _translation(start)
    end_position = _translation(end)
    world_delta = tuple(
        end_position[index] - start_position[index] for index in range(3)
    )
    return tuple(
        sum(world_delta[row] * start[row][column] for row in range(3))
        for column in range(3)
    )


def _step_energy(
    extrinsics: dict[str, dict[str, str]], camera: str, left: int, right: int
) -> float:
    first = _pose(extrinsics, left, camera)
    second = _pose(extrinsics, right, camera)
    first_position = _translation(first)
    second_position = _translation(second)
    translation = math.sqrt(
        sum((second_position[index] - first_position[index]) ** 2 for index in range(3))
    )
    return translation + 2.0 * _rotation_angle_degrees(first, second)


def _speed_phrase(extrinsics: dict[str, dict[str, str]], segment: ShotSegment) -> str:
    if segment.frame_count < 8:
        return "at a steady pace"
    quarter = max(2, segment.frame_count // 4)
    early = [
        _step_energy(extrinsics, segment.camera, frame, frame + 1)
        for frame in range(segment.start_frame, segment.start_frame + quarter - 1)
    ]
    late = [
        _step_energy(extrinsics, segment.camera, frame, frame + 1)
        for frame in range(segment.end_frame - quarter + 1, segment.end_frame)
    ]
    early_mean = sum(early) / max(1, len(early))
    late_mean = sum(late) / max(1, len(late))
    if early_mean < 1e-6 and late_mean < 1e-6:
        return "without camera motion"
    ratio = late_mean / max(early_mean, 1e-6)
    if ratio > 1.35:
        return "with a gradual acceleration"
    if ratio < 0.74:
        return "with a gradual ease-out"
    return "at a steady pace"


def describe_segment(
    extrinsics: dict[str, dict[str, str]], segment: ShotSegment
) -> dict[str, Any]:
    start = _pose(extrinsics, segment.start_frame, segment.camera)
    end = _pose(extrinsics, segment.end_frame, segment.camera)
    displacement = _local_displacement(start, end)
    distance = math.sqrt(sum(value * value for value in displacement))
    rotation = _rotation_angle_degrees(start, end)
    speed = _speed_phrase(extrinsics, segment)

    if distance < 0.5 and rotation < 0.5:
        motion_class = "locked"
        movement = "hold a locked-off viewpoint"
    elif distance < 0.5:
        motion_class = "pan_or_tilt"
        movement = "use a smooth pan-or-tilt reorientation"
    else:
        absolute = tuple(abs(value) for value in displacement)
        dominant = absolute.index(max(absolute))
        if dominant == 2 and absolute[2] > 1.35 * max(absolute[0], absolute[1]):
            motion_class = "crane"
            direction = "rising" if displacement[2] > 0 else "descending"
            movement = f"use a smooth {direction} crane move"
        elif dominant == 1 and absolute[1] > 1.35 * max(absolute[0], absolute[2]):
            motion_class = "lateral_track"
            direction = "camera-right" if displacement[1] > 0 else "camera-left"
            movement = f"use a smooth lateral track toward {direction}"
        elif dominant == 0 and absolute[0] > 1.35 * max(absolute[1], absolute[2]):
            motion_class = "dolly"
            direction = "forward" if displacement[0] > 0 else "backward"
            movement = f"use a smooth {direction} dolly move"
        else:
            motion_class = "compound_track"
            movement = (
                "use a smooth compound tracking move with depth and lateral change"
            )
        if rotation >= 4.0:
            movement += " while noticeably reorienting the view"

    natural = f"{movement} {speed}"
    return {
        "camera": segment.camera,
        "start_frame": segment.start_frame,
        "end_frame": segment.end_frame,
        "frame_count": segment.frame_count,
        "motion_class": motion_class,
        "movement_description": natural,
        "local_displacement": [round(value, 6) for value in displacement],
        "translation_distance": round(distance, 6),
        "rotation_degrees": round(rotation, 6),
    }


def build_shot_plan(
    candidate: Candidate,
    extrinsics: dict[str, dict[str, str]],
    input_compositions: tuple[dict[str, Any], ...],
    compositions: tuple[dict[str, Any], ...],
    selection_audit: dict[str, Any],
) -> dict[str, Any]:
    if len(input_compositions) != len(candidate.segments):
        raise ValueError("input composition records must align with target segments")
    if len(compositions) != len(candidate.segments):
        raise ValueError("composition records must align with target shot segments")
    segments = []
    for segment, composition in zip(candidate.segments, compositions):
        description = describe_segment(extrinsics, segment)
        description["composition"] = composition
        segments.append(description)
    return {
        "shot_count": len(segments),
        "cut_before_frames": list(candidate.cut_before_frames),
        "input_composition": list(input_compositions),
        "composition_policy": {
            "detector": PERSON_DETECTOR_NAME,
            "detector_sha256": PERSON_DETECTOR_SHA256,
            "anchor_policy": "first-middle-final-frame-of-each-shot",
            "minimum_detection_rate": MIN_DETECTION_RATE,
            "subject_height_ratio": [
                MIN_SUBJECT_HEIGHT_RATIO,
                MAX_SUBJECT_HEIGHT_RATIO,
            ],
            "minimum_horizontal_safe_margin": MIN_HORIZONTAL_SAFE_MARGIN,
            "minimum_vertical_safe_margin": MIN_VERTICAL_SAFE_MARGIN,
            "maximum_horizontal_center_offset": MAX_HORIZONTAL_CENTER_OFFSET,
            "vertical_center_range": [MIN_VERTICAL_CENTER, MAX_VERTICAL_CENTER],
            "maximum_center_drift": MAX_CENTER_DRIFT,
            "maximum_elevation_percentile": MAX_ELEVATION_PERCENTILE,
            "limited_range_black_y": LIMITED_RANGE_BLACK_Y,
            "minimum_full_frame_limited_y_mean": MIN_FULL_FRAME_LIMITED_Y_MEAN,
            "minimum_performer_roi_limited_y_mean": MIN_PERFORMER_ROI_LIMITED_Y_MEAN,
            "visible_motion_metric": (
                "median_adjacent_frame_p75_absolute_limited_y_delta"
            ),
            "minimum_visible_motion_p75": MIN_VISIBLE_MOTION_P75,
            "input_high_visible_motion_p75": INPUT_HIGH_VISIBLE_MOTION_P75,
            "minimum_target_input_motion_ratio": MIN_TARGET_INPUT_MOTION_RATIO,
        },
        "selection_audit": selection_audit,
        "segments": segments,
    }


def build_prompt(shot_plan: dict[str, Any]) -> str:
    shot_blocks: list[str] = []
    for shot_number, segment in enumerate(shot_plan["segments"], start=1):
        start = int(segment["start_frame"]) + 1
        end = int(segment["end_frame"]) + 1
        shot_scale = str(segment["composition"]["shot_scale"])
        viewpoint = str(segment["composition"]["viewpoint"])
        viewpoint_suffix = " human-operated viewpoint"
        if viewpoint.endswith(viewpoint_suffix):
            viewpoint = viewpoint[: -len(viewpoint_suffix)] + " angle"
        movement = str(segment["movement_description"]).rstrip(".")
        lines = [
            f"Shot {shot_number}, frames {start}\u2013{end}:",
            f"{shot_scale[:1].upper() + shot_scale[1:]}, {viewpoint}.",
            f"{movement[:1].upper() + movement[1:]}.",
        ]
        if shot_number < int(shot_plan["shot_count"]):
            lines.append(f"Hard cut before frame {end + 1}.")
        shot_blocks.append("\n".join(lines))
    return (
        f"Create one synchronized {NUM_FRAMES}-frame, {FPS:g}-fps target video from the input, "
        f"following this {shot_plan['shot_count']}-shot plan.\n\n"
        + "\n\n".join(shot_blocks)
        + "\n\n"
        + PROMPT_CONSTRAINTS
    )
