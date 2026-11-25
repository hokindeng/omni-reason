"""Deterministic Argoverse 2 Raw discovery, pairing, and Feather loading."""

from __future__ import annotations

import bisect
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .config import (
    CAMERA_NAME,
    EXCLUDED_CANDIDATE_LOGS,
    EXPECTED_FULL_SAMPLES,
    EXPECTED_SOURCE_LOGS,
    MAX_CAMERA_PAIR_OFFSET_NS,
    SOURCE_LOG_COUNTS,
    SOURCE_SPLITS,
    WINDOWS_PER_LOG,
)
from .geometry import Camera, SE3, camera_from_rows, se3_from_row


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    split: str
    log_id: str
    window_index: int

    @property
    def sample_id(self) -> str:
        return f"Task_438_time_to_collision_risk_visualization_{self.ordinal:09d}"


@dataclass(frozen=True)
class LogData:
    annotations: list[dict[str, object]]
    annotation_timestamps: list[int]
    poses: dict[int, SE3]
    camera: Camera
    camera_images: dict[int, Path]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_summary(path: Path) -> dict[str, object]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("schema") != "task438-av2-raw-summary/1":
        raise ValueError("unexpected Raw summary schema")
    return summary


def validate_local_raw(
    raw_root: Path, inventory_path: Path, summary_path: Path
) -> dict[str, object]:
    summary = read_summary(summary_path)
    digest = sha256_file(inventory_path)
    if digest != summary.get("upstream_inventory_sha256"):
        raise ValueError("Raw inventory SHA-256 differs from the frozen summary")
    count = 0
    byte_count = 0
    with inventory_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            path = raw_root / str(record["relative_key"])
            expected_size = int(record["size"])
            if not path.is_file() or path.stat().st_size != expected_size:
                raise ValueError(
                    f"missing or size-mismatched Raw object: {record['relative_key']}"
                )
            count += 1
            byte_count += expected_size
    if count != int(summary["upstream_object_count"]) or byte_count != int(
        summary["upstream_bytes"]
    ):
        raise ValueError("local Raw totals differ from the frozen summary")
    return {
        "inventory_sha256": digest,
        "object_count": count,
        "bytes": byte_count,
        "valid": True,
    }


def discover_logs(
    raw_root: Path, summary_path: Path | None, require_full: bool
) -> dict[str, list[str]]:
    if summary_path is not None and summary_path.is_file():
        summary = read_summary(summary_path)
        logs = {
            split: [str(value) for value in summary["log_ids"][split]]
            for split in SOURCE_SPLITS
        }
    else:
        logs = {
            split: sorted(
                path.name
                for path in (raw_root / "av2" / "sensor" / split).glob("*")
                if path.is_dir()
            )
            for split in SOURCE_SPLITS
        }
    for split in SOURCE_SPLITS:
        if logs[split] != sorted(set(logs[split])):
            raise ValueError(f"{split} log IDs are not unique and lexically ordered")
        if require_full and len(logs[split]) != SOURCE_LOG_COUNTS[split]:
            raise ValueError(f"{split} log count differs from frozen source scope")
    if require_full and sum(map(len, logs.values())) != EXPECTED_SOURCE_LOGS:
        raise ValueError("total annotated log count differs from frozen source scope")
    return logs


def candidate_inventory(
    raw_root: Path, summary_path: Path | None, require_full: bool = True
) -> list[Candidate]:
    logs = discover_logs(raw_root, summary_path, require_full)
    candidates: list[Candidate] = []
    for split in SOURCE_SPLITS:
        for log_id in logs[split]:
            if (split, log_id) in EXCLUDED_CANDIDATE_LOGS:
                continue
            for window_index in range(WINDOWS_PER_LOG):
                candidates.append(
                    Candidate(
                        ordinal=len(candidates),
                        split=split,
                        log_id=log_id,
                        window_index=window_index,
                    )
                )
    if require_full and len(candidates) != EXPECTED_FULL_SAMPLES:
        raise ValueError("candidate count differs from frozen 2,544-sample mapping")
    return candidates


def select_candidates(
    candidates: list[Candidate], num_samples: int | None, ordinals: list[int] | None
) -> list[Candidate]:
    if num_samples is not None and num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    if ordinals is not None:
        if len(ordinals) != len(set(ordinals)):
            raise ValueError("ordinals must be unique")
        if any(value < 0 or value >= len(candidates) for value in ordinals):
            raise ValueError("ordinal outside candidate inventory")
        return [candidates[value] for value in ordinals]
    return candidates[: num_samples if num_samples is not None else len(candidates)]


def _single_sensor_row(path: Path, sensor_name: str) -> dict[str, object]:
    rows = pl.read_ipc(path).filter(pl.col("sensor_name") == sensor_name).to_dicts()
    if len(rows) != 1:
        raise ValueError(f"expected one {sensor_name} row in {path}")
    return rows[0]


def load_log(
    raw_root: Path,
    split: str,
    log_id: str,
    camera_timestamps: list[int] | None = None,
) -> LogData:
    log_root = raw_root / "av2" / "sensor" / split / log_id
    annotations = pl.read_ipc(log_root / "annotations.feather").to_dicts()
    annotation_timestamps = sorted({int(row["timestamp_ns"]) for row in annotations})
    if len(annotation_timestamps) < 150:
        raise ValueError(f"{split}/{log_id} has fewer than 150 annotated timestamps")
    pose_rows = pl.read_ipc(log_root / "city_SE3_egovehicle.feather").to_dicts()
    poses = {int(row["timestamp_ns"]): se3_from_row(row) for row in pose_rows}
    required_pose_timestamps = set(annotation_timestamps)

    image_root = log_root / "sensors" / "cameras" / CAMERA_NAME
    if camera_timestamps is None:
        camera_images = {
            int(path.stem): path for path in sorted(image_root.glob("*.jpg"))
        }
    else:
        if camera_timestamps != sorted(set(camera_timestamps)):
            raise ValueError("camera timestamps must be unique and ordered")
        camera_images = {
            timestamp: image_root / f"{timestamp}.jpg"
            for timestamp in camera_timestamps
        }
    if len(camera_images) < 300:
        raise ValueError(f"{split}/{log_id} has fewer than 300 front-center images")
    required_pose_timestamps.update(camera_images)
    missing = required_pose_timestamps.difference(poses)
    if missing:
        raise ValueError(f"{split}/{log_id} lacks {len(missing)} exact sensor poses")

    camera = camera_from_rows(
        _single_sensor_row(
            log_root / "calibration" / "egovehicle_SE3_sensor.feather", CAMERA_NAME
        ),
        _single_sensor_row(
            log_root / "calibration" / "intrinsics.feather", CAMERA_NAME
        ),
    )
    return LogData(
        annotations=annotations,
        annotation_timestamps=annotation_timestamps,
        poses=poses,
        camera=camera,
        camera_images=camera_images,
    )


def pair_camera_timestamps(
    annotation_timestamps: list[int], camera_timestamps: list[int]
) -> list[int]:
    paired: list[int] = []
    for timestamp in annotation_timestamps:
        insertion = bisect.bisect_left(camera_timestamps, timestamp)
        options = camera_timestamps[
            max(0, insertion - 1) : min(len(camera_timestamps), insertion + 1)
        ]
        if not options:
            raise ValueError("no camera frame available")
        selected = min(options, key=lambda value: (abs(value - timestamp), value))
        if abs(selected - timestamp) > MAX_CAMERA_PAIR_OFFSET_NS:
            raise ValueError("nearest camera frame exceeds 50 ms pairing tolerance")
        paired.append(selected)
    if len(paired) != len(set(paired)):
        raise ValueError("annotation timestamps do not map one-to-one to camera frames")
    return paired
