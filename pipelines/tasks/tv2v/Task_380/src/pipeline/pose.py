"""MARS pose loading, shape checks, and per-window quality accounting."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import BODY_PARTS, DEFAULT_CONFIG, PipelineConfig


@dataclass(frozen=True)
class PoseWindow:
    keypoints: list[Any]
    scores: list[Any]
    bscores: list[Any]
    bbox: list[Any]
    invalid_frame_count: int
    valid_point_fraction: float
    minimum_point_score: float


def load_pose(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    required = {"keypoints", "scores", "bscores", "bbox"}
    if set(payload) not in (required, required | {"crop_bounds"}):
        raise ValueError("MARS pose JSON fields differ from the frozen contract")
    # Three publisher v1.7 files retain this unused placeholder. Coordinates
    # in those files are already in the full 1024x570 frame reference system.
    if "crop_bounds" in payload and payload["crop_bounds"] != []:
        raise ValueError("MARS crop_bounds must be the known empty placeholder")
    payload = {key: payload[key] for key in required}
    lengths = {len(payload[key]) for key in required}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) <= 0:
        raise ValueError("MARS pose arrays have inconsistent frame counts")
    return payload


def _point_valid(x: Any, y: Any, score: Any, config: PipelineConfig) -> bool:
    return (
        isinstance(x, (int, float))
        and isinstance(y, (int, float))
        and isinstance(score, (int, float))
        and math.isfinite(float(x))
        and math.isfinite(float(y))
        and math.isfinite(float(score))
        and 0 <= float(x) < config.width
        and 0 <= float(y) < config.height
        and float(score) >= config.min_keypoint_score
    )


def pose_window(
    payload: dict[str, Any],
    start: int,
    stop: int,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> PoseWindow:
    if not 0 <= start < stop <= len(payload["keypoints"]):
        raise ValueError("pose window is outside available frames")
    keypoints = payload["keypoints"][start:stop]
    scores = payload["scores"][start:stop]
    bscores = payload["bscores"][start:stop]
    bbox = payload["bbox"][start:stop]
    invalid_frames = 0
    valid_points = 0
    all_scores: list[float] = []
    for frame_points, frame_scores, frame_bscores, frame_bbox in zip(
        keypoints, scores, bscores, bbox, strict=True
    ):
        if (
            len(frame_points) != 2
            or len(frame_scores) != 2
            or len(frame_bscores) != 2
            or len(frame_bbox) != 2
        ):
            raise ValueError("MARS pose frame does not contain exactly two mice")
        mouse_counts = []
        for mouse in range(2):
            if (
                len(frame_points[mouse]) != 2
                or any(len(axis) != len(BODY_PARTS) for axis in frame_points[mouse])
                or len(frame_scores[mouse]) != len(BODY_PARTS)
                or len(frame_bbox[mouse]) != 4
            ):
                raise ValueError("MARS pose mouse shape is invalid")
            count = 0
            for index, score in enumerate(frame_scores[mouse]):
                x = frame_points[mouse][0][index]
                y = frame_points[mouse][1][index]
                if _point_valid(x, y, score, config):
                    count += 1
                    valid_points += 1
                if isinstance(score, (int, float)) and math.isfinite(float(score)):
                    all_scores.append(float(score))
            mouse_counts.append(count)
        if min(mouse_counts) < config.minimum_valid_points_per_mouse:
            invalid_frames += 1
    frames = stop - start
    if invalid_frames / frames > config.maximum_invalid_frame_fraction:
        raise ValueError(
            f"pose window exceeds invalid-frame threshold: {invalid_frames}/{frames}"
        )
    return PoseWindow(
        keypoints=keypoints,
        scores=scores,
        bscores=bscores,
        bbox=bbox,
        invalid_frame_count=invalid_frames,
        valid_point_fraction=valid_points / (frames * 2 * len(BODY_PARTS)),
        minimum_point_score=min(all_scores) if all_scores else 0.0,
    )


def valid_points(
    frame_points: Any, frame_scores: Any, mouse: int, config: PipelineConfig
) -> dict[int, tuple[float, float]]:
    points: dict[int, tuple[float, float]] = {}
    for index in range(len(BODY_PARTS)):
        x, y, score = (
            frame_points[mouse][0][index],
            frame_points[mouse][1][index],
            frame_scores[mouse][index],
        )
        if _point_valid(x, y, score, config):
            points[index] = (float(x), float(y))
    return points
