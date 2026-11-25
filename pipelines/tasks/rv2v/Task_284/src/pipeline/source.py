"""Frozen Task 284 source roster and DROID EEF candidate discovery."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from . import config
from .geometry import eef_axis_points_base, eef_visibility_facts, project_base_points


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
    minimum_visible_axes: int
    minimum_projected_axis_length_px: float
    mean_projected_axis_length_px: float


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
    result = ObjectSpec(**value)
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
        raise ValueError("unexpected Task 284 roster fields")
    if record["schema_version"] != "tv2v-task284-source-roster/1":
        raise ValueError("unexpected Task 284 roster schema")
    expected_fields = {
        "source_id", "lab", "episode", "camera_serial", "camera_role",
        "video_width", "video_height", "intrinsic_matrix", "intrinsic_source",
        "camera_to_base_xyz_euler", "extrinsic_source", "video", "trajectory",
    }
    sources = []
    for value in record["sources"]:
        if set(value) != expected_fields:
            raise ValueError("unexpected Task 284 source fields")
        matrix = np.asarray(value["intrinsic_matrix"], dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("intrinsic_matrix must be finite 3x3")
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0 or not np.allclose(matrix[2], (0, 0, 1)):
            raise ValueError("intrinsic_matrix is not a valid calibrated pinhole matrix")
        if value["camera_role"] not in {"ext1_left", "ext2_left"}:
            raise ValueError("Task 284 accepts only fixed external left cameras")
        camera_to_base = np.asarray(value["camera_to_base_xyz_euler"], dtype=np.float64)
        if camera_to_base.shape != (6,) or not np.all(np.isfinite(camera_to_base)):
            raise ValueError("camera_to_base_xyz_euler must be a finite 6-vector")
        for field in ("intrinsic_source", "extrinsic_source"):
            if not isinstance(value[field], str) or not value[field].strip():
                raise ValueError(f"every camera must bind a non-empty {field}")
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
    if not sources or len({source.source_id for source in sources}) != len(sources):
        raise ValueError("Task 284 roster must be non-empty with unique source IDs")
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
        eef = np.asarray(_require_h5_dataset(
            handle, "observation/robot_state/cartesian_position", shape_tail=(6,)
        ), dtype=np.float64)
        timestamps = np.asarray(_require_h5_dataset(
            handle, f"observation/timestamp/cameras/{serial}_estimated_capture", shape_tail=()
        ), dtype=np.int64)
        camera_type = _require_h5_dataset(
            handle, f"observation/camera_type/{serial}", shape_tail=()
        )
    lengths = {len(eef), len(timestamps), len(camera_type)}
    if len(lengths) != 1 or not lengths:
        raise ValueError(f"HDF5 row arrays disagree for {source.source_id}")
    if not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"camera timestamps are not strictly increasing for {source.source_id}")
    if not np.all(camera_type == 1):
        raise ValueError(f"camera is not fixed external type for {source.source_id}")
    video_frames = int(video["num_frames"])
    if video_frames not in {len(eef), len(eef) - 1}:
        raise ValueError(f"unexpected video/HDF5 row mismatch for {source.source_id}")
    available_rows = min(len(eef), video_frames)
    trailing_unpaired_rows = len(eef) - available_rows
    if not np.all(np.isfinite(eef[:available_rows])):
        raise ValueError(f"non-finite EEF pose row for {source.source_id}")

    intrinsic = np.asarray(source.intrinsic_matrix, dtype=np.float64)
    camera_to_base = np.asarray(source.camera_to_base_xyz_euler, dtype=np.float64)
    row_facts = []
    for row in range(available_rows):
        projection = project_base_points(
            eef_axis_points_base(eef[row]), camera_to_base, intrinsic
        )
        facts = eef_visibility_facts(
            projection, width=source.video_width, height=source.video_height
        )
        row_facts.append(facts)

    candidates = []
    length_floor = (
        config.MIN_PROJECTED_AXIS_LENGTH_PX_AT_720P * source.video_height / 720.0
    )
    for start in range(0, available_rows - config.FRAMES_PER_WINDOW + 1, config.WINDOW_STRIDE_FRAMES):
        rows = tuple(range(start, start + config.FRAMES_PER_WINDOW))
        facts = [row_facts[row] for row in rows]
        visible = [
            fact["visible_axes"] >= config.MIN_VISIBLE_AXES_PER_FRAME
            and fact["minimum_projected_axis_length_px"] >= length_floor
            for fact in facts
        ]
        fraction = sum(visible) / len(visible)
        if fraction + 1e-12 < config.MIN_VISIBLE_FRAME_FRACTION:
            continue
        candidates.append(Candidate(
            source=source, start_row=start, row_indices=rows,
            visible_frame_fraction=round(fraction, 6),
            minimum_visible_axes=min(int(f["visible_axes"]) for f in facts),
            minimum_projected_axis_length_px=round(
                min(float(f["minimum_projected_axis_length_px"]) for f in facts), 6
            ),
            mean_projected_axis_length_px=round(
                float(np.mean([f["mean_projected_axis_length_px"] for f in facts])), 6
            ),
        ))
    return candidates, {
        "source_id": source.source_id, "h5_rows": len(eef),
        "decoded_video_frames": video["num_frames"],
        "excluded_trailing_unpaired_rows": trailing_unpaired_rows,
        "container_fps_ignored": video["container_fps"],
        "paired_rows": available_rows, "eligible_windows": len(candidates),
    }
