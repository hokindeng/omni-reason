"""Waymo Perception v1.4.3 parsing and official-GT motion analysis."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .annotations import ProjectedBox, RenderAnnotation, resolve_and_smooth_track_speeds
from .config import (
    FRONT_CAMERA_ENUM,
    MIN_RENDERED_VEHICLE_BOX_AREA_RATIO,
    PROJECTED_OVERLAP_SUPPRESSION_RATIO,
)

FRONT_PROJECTED_ID_SUFFIX = "_FRONT"
NONVEHICLE_TYPE_NAMES = {
    0: "unknown",
    2: "pedestrian",
    3: "sign",
    4: "cyclist",
}


@dataclass(frozen=True)
class LaserFact:
    center_world: np.ndarray
    metadata_speed_mps: float | None


@dataclass(frozen=True)
class VisibleFact:
    track_id: str
    box: ProjectedBox
    camera_distance_meters: float


@dataclass(frozen=True)
class SceneAnalysis:
    context_name: str
    width: int
    height: int
    frame_count: int
    first_timestamp_micros: int
    last_timestamp_micros: int
    annotations_by_frame: tuple[tuple[RenderAnnotation, ...], ...]
    unique_vehicle_tracks: int
    annotated_vehicle_frames: int
    stationary_annotations: int
    moving_annotations: int
    official_vehicle_projections: int
    ignored_distant_vehicle_projections: int
    ignored_overlapping_vehicle_projections: int
    ignored_nonvehicle_projections: int
    ignored_nonvehicle_type_counts: dict[str, int]
    speed_source_counts: dict[str, int]
    annotation_digest: str


def iter_waymo_frames(path: Path) -> Iterator[Any]:
    """Yield official Frame protos without retaining five-camera payloads in memory."""
    try:
        import tensorflow as tf
        from waymo_open_dataset import dataset_pb2
    except ImportError as error:
        raise RuntimeError(
            "Waymo parsing requires the pinned Linux/Python 3.10 environment"
        ) from error
    dataset = tf.data.TFRecordDataset(str(path), compression_type="")
    for record in dataset.as_numpy_iterator():
        frame = dataset_pb2.Frame()
        frame.ParseFromString(record)
        yield frame


def _front_calibration(frame: Any) -> tuple[int, int, np.ndarray]:
    matches = [
        calibration
        for calibration in frame.context.camera_calibrations
        if int(calibration.name) == FRONT_CAMERA_ENUM
    ]
    if len(matches) != 1:
        raise ValueError("frame must contain exactly one FRONT camera calibration")
    calibration = matches[0]
    width, height = int(calibration.width), int(calibration.height)
    if width <= 0 or height <= 0:
        raise ValueError("FRONT camera calibration has invalid dimensions")
    extrinsic_values = np.asarray(calibration.extrinsic.transform, dtype=np.float64)
    if extrinsic_values.size != 16 or not np.all(np.isfinite(extrinsic_values)):
        raise ValueError("FRONT camera extrinsic is not a finite 4x4 transform")
    # Waymo defines this transform as camera frame -> vehicle frame. Its
    # translation therefore locates the camera optical center in vehicle space.
    camera_origin_vehicle = extrinsic_values.reshape(4, 4)[:3, 3]
    return width, height, camera_origin_vehicle


def front_image_bytes(frame: Any) -> bytes:
    matches = [image for image in frame.images if int(image.name) == FRONT_CAMERA_ENUM]
    if len(matches) != 1 or not matches[0].image:
        raise ValueError("frame must contain exactly one non-empty FRONT image")
    return bytes(matches[0].image)


def base_track_id_from_projected_id(projected_id: str) -> str:
    if not projected_id.endswith(FRONT_PROJECTED_ID_SUFFIX):
        raise ValueError("FRONT projected label ID lacks the official camera suffix")
    track_id = projected_id.removesuffix(FRONT_PROJECTED_ID_SUFFIX)
    if not track_id:
        raise ValueError("FRONT projected label has an empty base track ID")
    return track_id


def nonvehicle_type_name(label_type: int) -> str:
    try:
        return NONVEHICLE_TYPE_NAMES[label_type]
    except KeyError as error:
        raise ValueError(f"unsupported non-vehicle label type: {label_type}") from error


def is_nearby_vehicle_projection(
    box: ProjectedBox, width: int, height: int
) -> bool:
    """Return whether an official vehicle projection is large enough to render."""
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    area_ratio = box.length * box.width / (width * height)
    return area_ratio > MIN_RENDERED_VEHICLE_BOX_AREA_RATIO


def projected_box_overlap_ratio(first: ProjectedBox, second: ProjectedBox) -> float:
    """Return rectangle intersection area divided by the smaller box area."""
    first_left = first.center_x - first.length / 2.0
    first_right = first.center_x + first.length / 2.0
    first_top = first.center_y - first.width / 2.0
    first_bottom = first.center_y + first.width / 2.0
    second_left = second.center_x - second.length / 2.0
    second_right = second.center_x + second.length / 2.0
    second_top = second.center_y - second.width / 2.0
    second_bottom = second.center_y + second.width / 2.0
    intersection_width = max(
        0.0, min(first_right, second_right) - max(first_left, second_left)
    )
    intersection_height = max(
        0.0, min(first_bottom, second_bottom) - max(first_top, second_top)
    )
    smaller_area = min(first.length * first.width, second.length * second.width)
    if smaller_area <= 0.0:
        return 0.0
    return min(1.0, intersection_width * intersection_height / smaller_area)


def suppress_overlapping_vehicle_projections(
    candidates: list[VisibleFact],
) -> tuple[list[VisibleFact], int]:
    """Greedily retain nearer projections at the frozen inclusive threshold."""
    kept: list[VisibleFact] = []
    suppressed = 0
    for candidate in sorted(
        candidates,
        key=lambda item: (item.camera_distance_meters, item.track_id),
    ):
        if any(
            projected_box_overlap_ratio(candidate.box, prior.box)
            >= PROJECTED_OVERLAP_SUPPRESSION_RATIO
            for prior in kept
        ):
            suppressed += 1
            continue
        kept.append(candidate)
    return kept, suppressed


def camera_distance_meters(
    center_vehicle: np.ndarray, camera_origin_vehicle: np.ndarray
) -> float:
    """Measure one official 3D box center from the FRONT camera optical center."""
    center = np.asarray(center_vehicle, dtype=np.float64)
    origin = np.asarray(camera_origin_vehicle, dtype=np.float64)
    if center.shape != (3,) or origin.shape != (3,):
        raise ValueError("camera distance inputs must be three-dimensional")
    distance = float(np.linalg.norm(center - origin))
    if not math.isfinite(distance):
        raise ValueError("camera distance is not finite")
    return distance


def _metadata_speed(label: Any) -> float | None:
    if not label.HasField("metadata"):
        return None
    metadata = label.metadata
    fields = ("speed_x", "speed_y", "speed_z")
    if not all(metadata.HasField(field) for field in fields):
        return None
    values = [float(getattr(metadata, field)) for field in fields]
    speed = math.sqrt(sum(value * value for value in values))
    return speed if math.isfinite(speed) else None


def _world_center(label: Any, pose: np.ndarray) -> np.ndarray:
    center_vehicle = np.array(
        [label.box.center_x, label.box.center_y, label.box.center_z, 1.0],
        dtype=np.float64,
    )
    center_world = pose @ center_vehicle
    if not np.all(np.isfinite(center_world[:3])):
        raise ValueError("official 3D box center is not finite")
    return center_world[:3]


def analyze_segment(path: Path) -> SceneAnalysis:
    tracks: dict[str, dict[int, LaserFact]] = defaultdict(dict)
    visible_by_frame: list[list[VisibleFact]] = []
    timestamps: list[int] = []
    context_name: str | None = None
    dimensions: tuple[int, int] | None = None
    camera_origin_vehicle: np.ndarray | None = None
    official_vehicle_projections = 0
    ignored_distant_vehicle_projections = 0
    ignored_overlapping_vehicle_projections = 0
    ignored_nonvehicle_types: Counter[str] = Counter()

    for frame_index, frame in enumerate(iter_waymo_frames(path)):
        frame_context = str(frame.context.name)
        if not frame_context:
            raise ValueError("Waymo frame context name is empty")
        if context_name is None:
            context_name = frame_context
            width, height, camera_origin_vehicle = _front_calibration(frame)
            dimensions = (width, height)
        elif frame_context != context_name:
            raise ValueError("one TFRecord contains multiple context names")
        front_image_bytes(frame)
        timestamp = int(frame.timestamp_micros)
        if timestamps and timestamp <= timestamps[-1]:
            raise ValueError("Waymo frame timestamps are not strictly increasing")
        timestamps.append(timestamp)

        pose_values = np.asarray(frame.pose.transform, dtype=np.float64)
        if pose_values.size != 16:
            raise ValueError("Waymo frame pose is not a 4x4 transform")
        pose = pose_values.reshape(4, 4)
        laser_by_id: dict[str, Any] = {}
        for label in frame.laser_labels:
            track_id = str(label.id)
            if not track_id or track_id in laser_by_id:
                raise ValueError("laser label IDs must be non-empty and unique per frame")
            laser_by_id[track_id] = label
            if int(label.type) == 1:  # official Label.TYPE_VEHICLE
                tracks[track_id][frame_index] = LaserFact(
                    center_world=_world_center(label, pose),
                    metadata_speed_mps=_metadata_speed(label),
                )

        front_groups = [
            group
            for group in frame.projected_lidar_labels
            if int(group.name) == FRONT_CAMERA_ENUM
        ]
        if len(front_groups) != 1:
            raise ValueError("frame must contain exactly one FRONT projected-label group")
        visible: list[VisibleFact] = []
        seen_projected: set[str] = set()
        for projected in front_groups[0].labels:
            projected_id = str(projected.id)
            track_id = base_track_id_from_projected_id(projected_id)
            if track_id in seen_projected:
                raise ValueError("duplicate projected label ID in one FRONT frame")
            seen_projected.add(track_id)
            laser = laser_by_id.get(track_id)
            if laser is None:
                raise ValueError(
                    "FRONT projected label base ID lacks matching official 3D label"
                )
            if int(laser.type) != 1:
                ignored_nonvehicle_types[nonvehicle_type_name(int(laser.type))] += 1
                continue
            box = projected.box
            values = (box.center_x, box.center_y, box.length, box.width)
            if not all(math.isfinite(float(value)) for value in values):
                raise ValueError("official projected box contains a non-finite value")
            if box.length <= 0 or box.width <= 0:
                raise ValueError("official projected box must have positive dimensions")
            official_vehicle_projections += 1
            projected_box = ProjectedBox(
                center_x=float(box.center_x),
                center_y=float(box.center_y),
                length=float(box.length),
                width=float(box.width),
            )
            if not is_nearby_vehicle_projection(
                projected_box, dimensions[0], dimensions[1]
            ):
                ignored_distant_vehicle_projections += 1
                continue
            center_vehicle = np.array(
                [laser.box.center_x, laser.box.center_y, laser.box.center_z],
                dtype=np.float64,
            )
            visible.append(
                VisibleFact(
                    track_id=track_id,
                    box=projected_box,
                    camera_distance_meters=camera_distance_meters(
                        center_vehicle, camera_origin_vehicle
                    ),
                )
            )
        retained, suppressed = suppress_overlapping_vehicle_projections(visible)
        ignored_overlapping_vehicle_projections += suppressed
        visible_by_frame.append(sorted(retained, key=lambda item: item.track_id))

    if context_name is None or dimensions is None or not timestamps:
        raise ValueError("Waymo TFRecord contains no frames")

    smoothed_by_track: dict[str, dict[int, float]] = {}
    source_by_track: dict[str, dict[int, str]] = {}
    for track_id, frame_facts in tracks.items():
        smoothed, sources = resolve_and_smooth_track_speeds(
            {
                frame_index: fact.metadata_speed_mps
                for frame_index, fact in frame_facts.items()
            },
            {
                frame_index: fact.center_world
                for frame_index, fact in frame_facts.items()
            },
        )
        smoothed_by_track[track_id] = smoothed
        source_by_track[track_id] = sources

    annotations_by_frame: list[tuple[RenderAnnotation, ...]] = []
    source_counts: Counter[str] = Counter()
    stationary = 0
    moving = 0
    digest_rows: list[dict[str, Any]] = []
    visible_tracks: set[str] = set()
    for frame_index, visible in enumerate(visible_by_frame):
        annotations: list[RenderAnnotation] = []
        for fact in visible:
            if frame_index not in smoothed_by_track.get(fact.track_id, {}):
                raise ValueError("rendered vehicle has neither official nor derived speed")
            speed = smoothed_by_track[fact.track_id][frame_index]
            source = source_by_track[fact.track_id][frame_index]
            annotation = RenderAnnotation(fact.track_id, fact.box, speed)
            annotations.append(annotation)
            visible_tracks.add(fact.track_id)
            source_counts[source] += 1
            if annotation.moving:
                moving += 1
            else:
                stationary += 1
            digest_rows.append(
                {
                    "frame": frame_index,
                    "track": fact.track_id,
                    "box": [
                        fact.box.center_x,
                        fact.box.center_y,
                        fact.box.length,
                        fact.box.width,
                    ],
                    "speed_mps": speed,
                    "speed_source": source,
                }
            )
        annotations_by_frame.append(tuple(annotations))
    annotation_digest = hashlib.sha256(
        json.dumps(
            digest_rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    return SceneAnalysis(
        context_name=context_name,
        width=dimensions[0],
        height=dimensions[1],
        frame_count=len(timestamps),
        first_timestamp_micros=timestamps[0],
        last_timestamp_micros=timestamps[-1],
        annotations_by_frame=tuple(annotations_by_frame),
        unique_vehicle_tracks=len(visible_tracks),
        annotated_vehicle_frames=len(digest_rows),
        stationary_annotations=stationary,
        moving_annotations=moving,
        official_vehicle_projections=official_vehicle_projections,
        ignored_distant_vehicle_projections=ignored_distant_vehicle_projections,
        ignored_overlapping_vehicle_projections=(
            ignored_overlapping_vehicle_projections
        ),
        ignored_nonvehicle_projections=sum(ignored_nonvehicle_types.values()),
        ignored_nonvehicle_type_counts=dict(sorted(ignored_nonvehicle_types.items())),
        speed_source_counts=dict(sorted(source_counts.items())),
        annotation_digest=annotation_digest,
    )
