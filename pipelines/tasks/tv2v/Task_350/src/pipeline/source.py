from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core.base import canonical_json

from .config import (
    CAMERAS,
    CLASS_NAMES,
    MAX_TIME_DELTA_SECONDS,
    MIN_MASK_PIXELS_PER_FRAME,
    MIN_VISIBLE_FRAMES,
    SEMSEG_SEQUENCE_IDS,
    SOURCE_ARCHIVE_SHA256,
    TASK_ID,
    TASK_NAME,
    WINDOW_FRAMES,
    WINDOW_STRIDE,
)
from .render import build_support, load_selected_points


@dataclass(frozen=True)
class Candidate:
    canonical_index: int
    sequence_id: str
    camera: str
    window_start: int
    visible_frames: int
    class_visible_frames: dict[int, int]
    maximum_mask_pixels: int
    sequence_root: Path

    @property
    def window_stop(self) -> int:
        return self.window_start + WINDOW_FRAMES

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.canonical_index:09d}"

    @property
    def stable_key(self) -> str:
        return f"{self.sequence_id}:{self.camera}:{self.window_start:02d}-{self.window_stop - 1:02d}"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def nearest_lidar_indices(
    camera_times: list[float], lidar_times: list[float]
) -> tuple[int, ...]:
    lidar = np.asarray(lidar_times, dtype=np.float64)
    result: list[int] = []
    for timestamp in camera_times:
        index = int(np.argmin(np.abs(lidar - timestamp)))
        delta = abs(float(lidar[index]) - timestamp)
        if delta > MAX_TIME_DELTA_SECONDS:
            raise ValueError(
                f"camera/LiDAR timestamp delta {delta:.6f}s exceeds contract"
            )
        result.append(index)
    return tuple(result)


def validate_sequence(sequence_root: Path) -> None:
    classes_path = sequence_root / "annotations" / "semseg" / "classes.json"
    classes = _read_json(classes_path)
    if any(
        classes.get(str(class_id)) != name for class_id, name in CLASS_NAMES.items()
    ):
        raise ValueError(f"PandaSet ontology drift in {sequence_root.name}")
    required = [sequence_root / "lidar" / "timestamps.json"]
    for camera in CAMERAS:
        root = sequence_root / "camera" / camera
        required += [
            root / "poses.json",
            root / "timestamps.json",
            root / "intrinsics.json",
            root / "00.jpg",
        ]
    for index in range(80):
        stem = f"{index:02d}"
        required += [
            sequence_root / "lidar" / f"{stem}.pkl.gz",
            sequence_root / "annotations" / "semseg" / f"{stem}.pkl.gz",
        ]
    missing = [
        path for path in required if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        raise ValueError(
            f"incomplete PandaSet sequence {sequence_root.name}: {missing[0]}"
        )


def build_manifest(raw_root: Path) -> dict[str, Any]:
    dataset_root = raw_root / "pandaset"
    retained: list[dict[str, Any]] = []
    canonical_index = 0
    sequence_counts: dict[str, int] = {}
    for sequence_id in SEMSEG_SEQUENCE_IDS:
        sequence_root = dataset_root / sequence_id
        validate_sequence(sequence_root)
        lidar_times = [
            float(value)
            for value in _read_json(sequence_root / "lidar" / "timestamps.json")
        ]
        point_cache = [
            load_selected_points(sequence_root, index) for index in range(80)
        ]
        sequence_retained = 0
        for camera in CAMERAS:
            camera_root = sequence_root / "camera" / camera
            poses = _read_json(camera_root / "poses.json")
            camera_times = [
                float(value) for value in _read_json(camera_root / "timestamps.json")
            ]
            intrinsics_raw = _read_json(camera_root / "intrinsics.json")
            intrinsics = {
                key: float(intrinsics_raw[key]) for key in ("fx", "fy", "cx", "cy")
            }
            with Image.open(camera_root / "00.jpg") as image:
                source_width, source_height = image.size
            lidar_indices = nearest_lidar_indices(camera_times, lidar_times)
            frame_pixels: list[int] = []
            frame_classes: list[set[int]] = []
            for frame_index, lidar_index in enumerate(lidar_indices):
                points, labels = point_cache[lidar_index]
                support = build_support(
                    points,
                    labels,
                    poses[frame_index],
                    intrinsics,
                    source_width=source_width,
                    source_height=source_height,
                )
                frame_pixels.append(support.total_pixels)
                frame_classes.append(
                    {
                        key
                        for key, value in support.pixel_counts.items()
                        if value >= MIN_MASK_PIXELS_PER_FRAME
                    }
                )
            for start in range(0, 80 - WINDOW_FRAMES + 1, WINDOW_STRIDE):
                canonical_index += 1
                stop = start + WINDOW_FRAMES
                visible_frames = sum(
                    bool(values) for values in frame_classes[start:stop]
                )
                class_visible = {
                    class_id: sum(
                        class_id in values for values in frame_classes[start:stop]
                    )
                    for class_id in CLASS_NAMES
                }
                if visible_frames < MIN_VISIBLE_FRAMES:
                    continue
                retained.append(
                    {
                        "canonical_index": canonical_index,
                        "sequence_id": sequence_id,
                        "camera": camera,
                        "window_start": start,
                        "visible_frames": visible_frames,
                        "class_visible_frames": {
                            str(k): v for k, v in class_visible.items() if v
                        },
                        "maximum_mask_pixels": max(frame_pixels[start:stop]),
                    }
                )
                sequence_retained += 1
        sequence_counts[sequence_id] = sequence_retained
    payload: dict[str, Any] = {
        "schema": "task350-pandaset-candidate-manifest/1",
        "task_id": TASK_ID,
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "candidate_count_before_filter": canonical_index,
        "retained_positive_count": len(retained),
        "minimum_visible_frames": MIN_VISIBLE_FRAMES,
        "minimum_mask_pixels_per_frame": MIN_MASK_PIXELS_PER_FRAME,
        "sequence_retained_counts": sequence_counts,
        "candidates": retained,
    }
    payload["manifest_sha256"] = hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()
    return payload


def load_manifest(path: Path, raw_root: Path) -> tuple[Candidate, ...]:
    payload = _read_json(path)
    recorded = payload.pop("manifest_sha256", None)
    observed = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    payload["manifest_sha256"] = recorded
    if (
        recorded != observed
        or payload.get("schema") != "task350-pandaset-candidate-manifest/1"
    ):
        raise ValueError("candidate manifest identity/schema differs")
    if payload.get("source_archive_sha256") != SOURCE_ARCHIVE_SHA256:
        raise ValueError("candidate manifest source archive differs")
    result = []
    for item in payload["candidates"]:
        result.append(
            Candidate(
                canonical_index=int(item["canonical_index"]),
                sequence_id=str(item["sequence_id"]),
                camera=str(item["camera"]),
                window_start=int(item["window_start"]),
                visible_frames=int(item["visible_frames"]),
                class_visible_frames={
                    int(k): int(v) for k, v in item["class_visible_frames"].items()
                },
                maximum_mask_pixels=int(item["maximum_mask_pixels"]),
                sequence_root=raw_root / "pandaset" / str(item["sequence_id"]),
            )
        )
    return tuple(result)
