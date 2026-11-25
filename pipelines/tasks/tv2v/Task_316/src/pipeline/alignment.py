"""Strict full-sequence 3D/2D evidence parsing and same-view reprojection summaries."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import numpy as np

from .camera import CameraCalibration, project_distorted_points


@dataclass(frozen=True)
class SequenceReprojectionAudit:
    frame_count: int
    valid_frame_count: int
    valid_frame_fraction: float
    valid_point_count: int
    median_error_px: float
    p95_error_px: float
    maximum_error_px: float
    p95_frame_median_error_px: float
    observed_in_frame_fraction: float
    projected_in_frame_fraction: float


@dataclass(frozen=True)
class VisualHandMatch:
    side: str
    detection_index: int
    point_count: int
    median_error_px: float
    p95_error_px: float
    errors_px: tuple[float, ...]


def read_keypoint_jsonl(path: str | Path, *, coordinate_count: int) -> np.ndarray:
    """Read exact 21-joint JSONL as finite ``(frames,21,coordinates+confidence)``."""

    if coordinate_count not in {2, 3}:
        raise ValueError("coordinate_count must be 2 or 3")
    path = Path(path)
    rows = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    raise ValueError(f"blank keypoint row {line_number}: {path}")
                raw = json.loads(line)
                values = np.asarray(raw, dtype=np.float64)
                width = coordinate_count + 1
                if values.shape == (21 * width,):
                    values = values.reshape(21, width)
                if values.shape != (21, width):
                    raise ValueError(
                        f"keypoint row {line_number} has shape {values.shape}, "
                        f"expected (21,{width}): {path}"
                    )
                if not np.isfinite(values).all() or np.any(values[:, -1] < 0):
                    raise ValueError(f"invalid keypoint row {line_number}: {path}")
                rows.append(values)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse keypoint JSONL: {path}") from exc
    if not rows:
        raise ValueError(f"keypoint JSONL is empty: {path}")
    result = np.stack(rows)
    result.setflags(write=False)
    return result


def summarize_sequence_reprojection(
    points_3d: np.ndarray,
    observed_2d: np.ndarray,
    calibration: CameraCalibration,
    *,
    minimum_confidence: float = 0.0,
) -> SequenceReprojectionAudit:
    """Project every valid official 3D joint and summarize temporal pixel error."""

    points_3d = np.asarray(points_3d, dtype=np.float64)
    observed_2d = np.asarray(observed_2d, dtype=np.float64)
    if points_3d.ndim != 3 or points_3d.shape[1:] != (21, 4):
        raise ValueError("3D keypoints must have shape (frames,21,4)")
    if observed_2d.shape != (len(points_3d), 21, 3):
        raise ValueError("2D keypoints must have shape (same frames,21,3)")
    if not np.isfinite(points_3d).all() or not np.isfinite(observed_2d).all():
        raise ValueError("keypoint arrays must be finite")
    if not np.isfinite(minimum_confidence) or minimum_confidence < 0:
        raise ValueError("minimum confidence must be finite and non-negative")

    frame_count = len(points_3d)
    projected, _, depth_valid = project_distorted_points(
        points_3d[:, :, :3].reshape(-1, 3), calibration
    )
    projected = projected.reshape(frame_count, 21, 2)
    depth_valid = depth_valid.reshape(frame_count, 21)
    valid = (
        depth_valid
        & (points_3d[:, :, 3] > minimum_confidence)
        & (observed_2d[:, :, 2] > minimum_confidence)
        & np.isfinite(projected).all(axis=2)
    )
    if not valid.any():
        raise ValueError("no jointly valid 3D/2D points remain for reprojection")
    errors = np.linalg.norm(projected - observed_2d[:, :, :2], axis=2)
    flat_errors = errors[valid]
    per_frame_valid = valid.sum(axis=1)
    valid_frames = per_frame_valid > 0
    frame_medians = np.array(
        [np.median(errors[index][valid[index]]) for index in np.flatnonzero(valid_frames)]
    )
    observed_in_frame = (
        (observed_2d[:, :, 0] >= 0)
        & (observed_2d[:, :, 0] < calibration.width)
        & (observed_2d[:, :, 1] >= 0)
        & (observed_2d[:, :, 1] < calibration.height)
    )
    projected_in_frame = (
        (projected[:, :, 0] >= 0)
        & (projected[:, :, 0] < calibration.width)
        & (projected[:, :, 1] >= 0)
        & (projected[:, :, 1] < calibration.height)
    )
    return SequenceReprojectionAudit(
        frame_count=frame_count,
        valid_frame_count=int(np.count_nonzero(valid_frames)),
        valid_frame_fraction=float(np.mean(valid_frames)),
        valid_point_count=int(np.count_nonzero(valid)),
        median_error_px=float(np.median(flat_errors)),
        p95_error_px=float(np.percentile(flat_errors, 95)),
        maximum_error_px=float(np.max(flat_errors)),
        p95_frame_median_error_px=float(np.percentile(frame_medians, 95)),
        observed_in_frame_fraction=float(np.mean(observed_in_frame[valid])),
        projected_in_frame_fraction=float(np.mean(projected_in_frame[valid])),
    )


def choose_quantile_frames(valid_frames, count: int) -> tuple[int, ...]:
    """Choose deterministic inclusive quantiles from a boolean frame mask."""

    valid = np.asarray(valid_frames)
    if valid.ndim != 1 or valid.dtype != np.bool_:
        raise ValueError("valid_frames must be a one-dimensional boolean array")
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("quantile frame count must be a positive integer")
    indexes = np.flatnonzero(valid)
    if not len(indexes):
        raise ValueError("no valid frames are available for quantile selection")
    if len(indexes) <= count:
        return tuple(int(value) for value in indexes)
    positions = np.rint(np.linspace(0, len(indexes) - 1, count)).astype(int)
    selected = tuple(int(indexes[position]) for position in positions)
    if len(selected) != count or len(set(selected)) != count:
        raise RuntimeError("quantile frame selection produced duplicate indexes")
    return selected


def match_projected_hands(
    projected_by_side: dict[str, np.ndarray],
    valid_by_side: dict[str, np.ndarray],
    detections,
) -> dict[str, VisualHandMatch | None]:
    """Match up to two independent 2D detections to side-labelled 3D projections."""

    if set(projected_by_side) != {"left", "right"} or set(valid_by_side) != {
        "left",
        "right",
    }:
        raise ValueError("projected/valid dictionaries must contain left and right")
    detections = np.asarray(detections, dtype=np.float64)
    if detections.shape not in {(0, 21, 2), (1, 21, 2), (2, 21, 2)}:
        raise ValueError("detections must have shape (0..2,21,2)")
    if not np.isfinite(detections).all():
        raise ValueError("detections must be finite")
    sides = []
    errors = {}
    costs = {}
    for side in ("left", "right"):
        projected = np.asarray(projected_by_side[side], dtype=np.float64)
        valid = np.asarray(valid_by_side[side])
        if projected.shape != (21, 2) or valid.shape != (21,) or valid.dtype != np.bool_:
            raise ValueError("each projected hand/mask must have shapes (21,2)/(21,)")
        if not np.isfinite(projected[valid]).all():
            raise ValueError("valid projected hand points must be finite")
        if valid.any():
            sides.append(side)
            for detection_index, detection in enumerate(detections):
                values = np.linalg.norm(detection[valid] - projected[valid], axis=1)
                errors[(side, detection_index)] = values
                costs[(side, detection_index)] = float(np.median(values))
    matches: dict[str, VisualHandMatch | None] = {"left": None, "right": None}
    assignment_count = min(len(sides), len(detections))
    if not assignment_count:
        return matches
    choices = []
    if assignment_count == 1:
        choices = [((side, detection),) for side in sides for detection in range(len(detections))]
    else:
        choices = [
            tuple(zip(sides, detection_order))
            for detection_order in permutations(range(len(detections)), len(sides))
        ]
    assignment = min(
        choices,
        key=lambda pairs: (sum(costs[pair] for pair in pairs), pairs),
    )
    for side, detection_index in assignment:
        values = errors[(side, detection_index)]
        matches[side] = VisualHandMatch(
            side=side,
            detection_index=detection_index,
            point_count=int(len(values)),
            median_error_px=float(np.median(values)),
            p95_error_px=float(np.percentile(values, 95)),
            errors_px=tuple(float(value) for value in values),
        )
    return matches
