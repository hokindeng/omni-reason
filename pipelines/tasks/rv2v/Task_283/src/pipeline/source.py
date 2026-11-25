"""Frozen Task 283 source roster and DROID candidate discovery."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from . import config
from .geometry import (
    franka_skeleton_frames,
    project_base_points,
    projection_visibility_facts,
)


@dataclass(frozen=True)
class ObjectSpec:
    bucket: str
    key: str
    version_id: str
    bytes: int
    sha256: str

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    lab: str
    episode: str
    camera_serial: str
    camera_role: str
    video_width: int
    video_height: int
    intrinsic_matrix: tuple[tuple[float, float, float], ...]
    intrinsic_source: str
    camera_to_base_xyz_euler: tuple[float, ...]
    extrinsic_source: str
    video: ObjectSpec
    trajectory: ObjectSpec


@dataclass(frozen=True)
class Candidate:
    source: SourceSpec
    start_row: int
    row_indices: tuple[int, ...]
    visible_frame_fraction: float
    minimum_visible_segments: int
    minimum_projected_length_px: float
    mean_projected_length_px: float
    maximum_eef_closure_error_m: float


_EXTRINSIC_IOU_PATTERN = re.compile(r"; source GT; IoU ([0-9]+(?:\.[0-9]+)?)$")


def extrinsic_iou(source: SourceSpec) -> float:
    """Return the frozen calibration-overlap score bound in provenance."""
    match = _EXTRINSIC_IOU_PATTERN.search(source.extrinsic_source)
    if match is None:
        raise ValueError(f"missing source GT IoU for {source.source_id}")
    value = float(match.group(1))
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"invalid source GT IoU for {source.source_id}")
    return value


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _object(value: dict) -> ObjectSpec:
    required = {"bucket", "key", "version_id", "bytes", "sha256"}
    if set(value) != required:
        raise ValueError("roster object must contain exact immutable object fields")
    result = ObjectSpec(
        bucket=value["bucket"],
        key=value["key"],
        version_id=value["version_id"],
        bytes=value["bytes"],
        sha256=value["sha256"],
    )
    if not all(isinstance(v, str) and v for v in (result.bucket, result.key, result.version_id)):
        raise ValueError("roster S3 identity fields must be non-empty strings")
    if not isinstance(result.bytes, int) or result.bytes <= 0:
        raise ValueError("roster object bytes must be positive")
    if len(result.sha256) != 64 or any(c not in "0123456789abcdef" for c in result.sha256):
        raise ValueError("roster object sha256 must be lowercase 64-hex")
    return result


def load_roster(path: Path = config.DEFAULT_ROSTER_PATH) -> tuple[SourceSpec, ...]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if set(record) != {"schema_version", "sources"}:
        raise ValueError("unexpected Task 283 roster fields")
    if record["schema_version"] != "tv2v-task283-source-roster/1":
        raise ValueError("unexpected Task 283 roster schema")
    sources = []
    expected_fields = {
        "source_id", "lab", "episode", "camera_serial", "camera_role",
        "video_width", "video_height", "intrinsic_matrix", "intrinsic_source",
        "camera_to_base_xyz_euler", "extrinsic_source",
        "video", "trajectory",
    }
    for value in record["sources"]:
        if set(value) != expected_fields:
            raise ValueError("unexpected Task 283 source fields")
        matrix = np.asarray(value["intrinsic_matrix"], dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("intrinsic_matrix must be finite 3x3")
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.allclose(matrix[2], (0, 0, 1)):
            raise ValueError("intrinsic_matrix is not a valid calibrated pinhole matrix")
        if value["camera_role"] not in {"ext1_left", "ext2_left"}:
            raise ValueError("Task 283 accepts only fixed external left cameras")
        if not isinstance(value["intrinsic_source"], str) or not value["intrinsic_source"].strip():
            raise ValueError("every camera must bind a non-empty intrinsic_source")
        camera_to_base = np.asarray(value["camera_to_base_xyz_euler"], dtype=np.float64)
        if camera_to_base.shape != (6,) or not np.all(np.isfinite(camera_to_base)):
            raise ValueError("camera_to_base_xyz_euler must be a finite 6-vector")
        if not isinstance(value["extrinsic_source"], str) or not value["extrinsic_source"].strip():
            raise ValueError("every camera must bind a non-empty extrinsic_source")
        source = SourceSpec(
            source_id=value["source_id"], lab=value["lab"], episode=value["episode"],
            camera_serial=value["camera_serial"], camera_role=value["camera_role"],
            video_width=value["video_width"], video_height=value["video_height"],
            intrinsic_matrix=tuple(tuple(float(x) for x in row) for row in matrix),
            intrinsic_source=value["intrinsic_source"],
            camera_to_base_xyz_euler=tuple(float(x) for x in camera_to_base),
            extrinsic_source=value["extrinsic_source"], video=_object(value["video"]),
            trajectory=_object(value["trajectory"]),
        )
        if min(source.video_width, source.video_height) <= 0:
            raise ValueError("roster video geometry must be positive")
        sources.append(source)
    if not sources:
        raise ValueError("Task 283 roster must not be empty")
    if len({source.source_id for source in sources}) != len(sources):
        raise ValueError("Task 283 source IDs must be unique")
    return tuple(sources)


def validate_cached_object(path: Path, spec: ObjectSpec) -> None:
    if not path.is_file() or path.stat().st_size != spec.bytes:
        raise ValueError(f"cached object byte count differs from {spec.uri}")
    if file_sha256(path) != spec.sha256:
        raise ValueError(f"cached object SHA-256 differs from {spec.uri}")


def decoded_video_facts(path: Path) -> dict[str, int | float]:
    reader = imageio.get_reader(path)
    try:
        metadata = reader.get_meta_data()
        frame_count = int(reader.count_frames())
    finally:
        reader.close()
    width, height = (int(x) for x in metadata["size"])
    return {"width": width, "height": height, "num_frames": frame_count,
            "container_fps": float(metadata["fps"])}


def _require_h5_dataset(handle: h5py.File, path: str, *, shape_tail: tuple[int, ...]) -> np.ndarray:
    if path not in handle or not isinstance(handle[path], h5py.Dataset):
        raise ValueError(f"missing required HDF5 dataset: {path}")
    value = np.asarray(handle[path])
    if value.ndim != 1 + len(shape_tail) or value.shape[1:] != shape_tail:
        raise ValueError(f"unexpected HDF5 shape for {path}: {value.shape}")
    return value


def discover_candidates(source: SourceSpec, video_path: Path, h5_path: Path) -> tuple[list[Candidate], dict]:
    video = decoded_video_facts(video_path)
    if (video["width"], video["height"]) != (source.video_width, source.video_height):
        raise ValueError(f"decoded video geometry changed for {source.source_id}")
    with h5py.File(h5_path, "r") as handle:
        serial = source.camera_serial
        joints = np.asarray(_require_h5_dataset(
            handle, "observation/robot_state/joint_positions", shape_tail=(7,)
        ), dtype=np.float64)
        eef = np.asarray(_require_h5_dataset(
            handle, "observation/robot_state/cartesian_position", shape_tail=(6,)
        ), dtype=np.float64)
        timestamps = np.asarray(_require_h5_dataset(
            handle, f"observation/timestamp/cameras/{serial}_estimated_capture", shape_tail=()
        ), dtype=np.int64)
        camera_type = _require_h5_dataset(
            handle, f"observation/camera_type/{serial}", shape_tail=()
        )
    lengths = {len(joints), len(eef), len(timestamps), len(camera_type)}
    if len(lengths) != 1 or not lengths:
        raise ValueError(f"HDF5 row arrays disagree for {source.source_id}")
    if not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"camera timestamps are not strictly increasing for {source.source_id}")
    if not np.all(camera_type == 1):
        raise ValueError(f"camera is not fixed external type for {source.source_id}")
    available_rows = min(len(joints), int(video["num_frames"]))
    trailing_unpaired_rows = len(joints) - available_rows
    if trailing_unpaired_rows not in {0, 1}:
        raise ValueError(f"unexpected video/HDF5 row mismatch for {source.source_id}")
    minimum = np.asarray(config.JOINT_MIN_RAD) - config.JOINT_LIMIT_TOLERANCE_RAD
    maximum = np.asarray(config.JOINT_MAX_RAD) + config.JOINT_LIMIT_TOLERANCE_RAD
    if not np.all(np.isfinite(joints[:available_rows])):
        raise ValueError(f"non-finite joint row for {source.source_id}")
    if not np.all(np.isfinite(eef[:available_rows])):
        raise ValueError(f"non-finite Cartesian row for {source.source_id}")
    if np.any(joints[:available_rows] < minimum) or np.any(joints[:available_rows] > maximum):
        raise ValueError(f"out-of-model joint row for {source.source_id}")
    intrinsic = np.asarray(source.intrinsic_matrix, dtype=np.float64)
    camera_to_base = np.asarray(source.camera_to_base_xyz_euler, dtype=np.float64)
    row_facts = []
    closure_errors = []
    for row in range(available_rows):
        skeleton = franka_skeleton_frames(joints[row])
        closure = float(np.linalg.norm(skeleton.end_effector_matrix_base[:3, 3] - eef[row, :3]))
        if closure > config.MAX_EEF_CLOSURE_ERROR_M:
            raise ValueError(f"kinematic closure failure at {source.source_id} row {row}")
        projection = project_base_points(skeleton.points_base_m, camera_to_base, intrinsic)
        facts = projection_visibility_facts(
            projection, source.video_width, source.video_height
        )
        row_facts.append(facts)
        closure_errors.append(closure)
    candidates = []
    for start in range(0, available_rows - config.FRAMES_PER_WINDOW + 1, config.WINDOW_STRIDE_FRAMES):
        rows = tuple(range(start, start + config.FRAMES_PER_WINDOW))
        facts = [row_facts[row] for row in rows]
        visible = [
            f["visible_segments"] >= config.MIN_VISIBLE_SEGMENTS_PER_FRAME
            and f["projected_length_px"] >= config.MIN_PROJECTED_LENGTH_PX_AT_720P
            * source.video_height / 720.0
            for f in facts
        ]
        fraction = sum(visible) / len(visible)
        if fraction + 1e-12 < config.MIN_VISIBLE_FRAME_FRACTION:
            continue
        candidates.append(Candidate(
            source=source, start_row=start, row_indices=rows,
            visible_frame_fraction=round(fraction, 6),
            minimum_visible_segments=min(int(f["visible_segments"]) for f in facts),
            minimum_projected_length_px=round(min(float(f["projected_length_px"]) for f in facts), 6),
            mean_projected_length_px=round(float(np.mean([f["projected_length_px"] for f in facts])), 6),
            maximum_eef_closure_error_m=round(max(closure_errors[row] for row in rows), 12),
        ))
    return candidates, {
        "source_id": source.source_id, "h5_rows": len(joints),
        "decoded_video_frames": video["num_frames"],
        "excluded_trailing_unpaired_rows": trailing_unpaired_rows,
        "container_fps_ignored": video["container_fps"],
        "paired_rows": available_rows, "eligible_windows": len(candidates),
    }
