"""nuScenes scene inventory, frame selection, and annotation interpolation."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

from .config import (
    CAMERA_CHANNEL,
    FRAME_PERIOD_US,
    NUSCENES_VERSION,
    VEHICLE_CATEGORY_PREFIX,
)
from .geometry import slerp_wxyz


@dataclass(frozen=True)
class SceneRef:
    ordinal: int
    token: str
    name: str
    split: str
    first_sample_token: str
    last_sample_token: str
    log_token: str


@dataclass(frozen=True)
class SelectedFrame:
    index: int
    grid_timestamp_us: int
    source_timestamp_us: int
    sample_data_token: str
    filename: str
    ego_pose_token: str
    calibrated_sensor_token: str


@dataclass(frozen=True)
class VehicleState:
    instance_token: str
    category_name: str
    translation: np.ndarray
    size_wlh: np.ndarray
    rotation_wxyz: np.ndarray
    speed_mps: float
    lower_annotation_token: str
    upper_annotation_token: str
    fraction: float


def load_nuscenes(dataroot: Path) -> NuScenes:
    return NuScenes(version=NUSCENES_VERSION, dataroot=str(dataroot), verbose=False)


def scene_inventory(nusc: NuScenes) -> list[SceneRef]:
    splits = create_splits_scenes()
    split_by_name = {
        name: split
        for split in ("train", "val")
        for name in splits[split]
    }
    scenes = sorted(nusc.scene, key=lambda item: item["name"])
    result = []
    for ordinal, scene in enumerate(scenes):
        split = split_by_name.get(scene["name"])
        if split is None:
            raise ValueError(f"trainval scene lacks official split: {scene['name']}")
        result.append(
            SceneRef(
                ordinal=ordinal,
                token=scene["token"],
                name=scene["name"],
                split=split,
                first_sample_token=scene["first_sample_token"],
                last_sample_token=scene["last_sample_token"],
                log_token=scene["log_token"],
            )
        )
    return result


def sample_chain(nusc: NuScenes, scene: SceneRef) -> list[dict[str, Any]]:
    samples = []
    token = scene.first_sample_token
    while token:
        sample = nusc.get("sample", token)
        samples.append(sample)
        if token == scene.last_sample_token:
            break
        token = sample["next"]
    if not samples or samples[-1]["token"] != scene.last_sample_token:
        raise ValueError(f"broken sample chain for {scene.name}")
    timestamps = [int(sample["timestamp"]) for sample in samples]
    if timestamps != sorted(set(timestamps)):
        raise ValueError(f"non-monotonic sample timestamps for {scene.name}")
    return samples


def camera_chain(nusc: NuScenes, scene: SceneRef) -> list[dict[str, Any]]:
    samples = sample_chain(nusc, scene)
    first_timestamp = int(samples[0]["timestamp"])
    last_timestamp = int(samples[-1]["timestamp"])
    current = nusc.get("sample_data", samples[0]["data"][CAMERA_CHANNEL])
    while current["prev"]:
        current = nusc.get("sample_data", current["prev"])
    frames = []
    while True:
        timestamp = int(current["timestamp"])
        if first_timestamp <= timestamp <= last_timestamp:
            frames.append(current)
        if not current["next"]:
            break
        current = nusc.get("sample_data", current["next"])
    timestamps = [int(frame["timestamp"]) for frame in frames]
    if not frames or timestamps != sorted(set(timestamps)):
        raise ValueError(f"invalid CAM_FRONT chain for {scene.name}")
    return frames


def select_frames_10fps(
    samples: list[dict[str, Any]], frames: list[dict[str, Any]]
) -> list[SelectedFrame]:
    first_timestamp = int(samples[0]["timestamp"])
    last_timestamp = int(samples[-1]["timestamp"])
    frame_timestamps = [int(frame["timestamp"]) for frame in frames]
    selected = []
    used_tokens: set[str] = set()
    grid_timestamp = first_timestamp
    while grid_timestamp <= last_timestamp:
        insertion = bisect.bisect_left(frame_timestamps, grid_timestamp)
        candidate_indices = {
            max(0, min(len(frames) - 1, insertion - 1)),
            max(0, min(len(frames) - 1, insertion)),
        }
        best_index = min(
            candidate_indices,
            key=lambda index: (
                abs(frame_timestamps[index] - grid_timestamp),
                frame_timestamps[index],
            ),
        )
        frame = frames[best_index]
        if frame["token"] in used_tokens:
            grid_timestamp += FRAME_PERIOD_US
            continue
        used_tokens.add(frame["token"])
        selected.append(
            SelectedFrame(
                index=len(selected),
                grid_timestamp_us=grid_timestamp,
                source_timestamp_us=int(frame["timestamp"]),
                sample_data_token=frame["token"],
                filename=frame["filename"],
                ego_pose_token=frame["ego_pose_token"],
                calibrated_sensor_token=frame["calibrated_sensor_token"],
            )
        )
        grid_timestamp += FRAME_PERIOD_US
    return selected


def _vehicle_annotations(
    nusc: NuScenes, sample: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    result = {}
    for token in sample["anns"]:
        annotation = nusc.get("sample_annotation", token)
        instance = nusc.get("instance", annotation["instance_token"])
        category = nusc.get("category", instance["category_token"])
        if category["name"].startswith(VEHICLE_CATEGORY_PREFIX):
            result[annotation["instance_token"]] = {
                "annotation": annotation,
                "category_name": category["name"],
            }
    return result


def interpolate_vehicle_states(
    nusc: NuScenes,
    samples: list[dict[str, Any]],
    timestamp_us: int,
) -> list[VehicleState]:
    timestamps = [int(sample["timestamp"]) for sample in samples]
    if not timestamps[0] <= timestamp_us <= timestamps[-1]:
        return []
    lower_index = min(
        max(0, bisect.bisect_right(timestamps, timestamp_us) - 1),
        len(samples) - 2,
    )
    lower_sample = samples[lower_index]
    upper_sample = samples[lower_index + 1]
    lower_timestamp = int(lower_sample["timestamp"])
    upper_timestamp = int(upper_sample["timestamp"])
    fraction = (timestamp_us - lower_timestamp) / (upper_timestamp - lower_timestamp)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("interpolation fraction left the adjacent sample interval")
    lower = _vehicle_annotations(nusc, lower_sample)
    upper = _vehicle_annotations(nusc, upper_sample)
    states = []
    for instance_token in sorted(lower.keys() & upper.keys()):
        first = lower[instance_token]
        second = upper[instance_token]
        if first["category_name"] != second["category_name"]:
            raise ValueError("vehicle category changed within one instance")
        ann0 = first["annotation"]
        ann1 = second["annotation"]
        velocity0 = np.asarray(nusc.box_velocity(ann0["token"]), dtype=np.float64)
        velocity1 = np.asarray(nusc.box_velocity(ann1["token"]), dtype=np.float64)
        if not np.all(np.isfinite(velocity0)) or not np.all(np.isfinite(velocity1)):
            continue
        speed0 = float(np.linalg.norm(velocity0))
        speed1 = float(np.linalg.norm(velocity1))
        states.append(
            VehicleState(
                instance_token=instance_token,
                category_name=first["category_name"],
                translation=(1.0 - fraction) * np.asarray(ann0["translation"], dtype=np.float64)
                + fraction * np.asarray(ann1["translation"], dtype=np.float64),
                size_wlh=(1.0 - fraction) * np.asarray(ann0["size"], dtype=np.float64)
                + fraction * np.asarray(ann1["size"], dtype=np.float64),
                rotation_wxyz=slerp_wxyz(ann0["rotation"], ann1["rotation"], fraction),
                speed_mps=(1.0 - fraction) * speed0 + fraction * speed1,
                lower_annotation_token=ann0["token"],
                upper_annotation_token=ann1["token"],
                fraction=fraction,
            )
        )
    return states


def iter_scene_frames(
    nusc: NuScenes, scene: SceneRef
) -> Iterator[tuple[SelectedFrame, list[VehicleState]]]:
    samples = sample_chain(nusc, scene)
    selected = select_frames_10fps(samples, camera_chain(nusc, scene))
    for frame in selected:
        yield frame, interpolate_vehicle_states(nusc, samples, frame.source_timestamp_us)
