"""Deterministic scene catalog for OpenLane-V2 subset_A and AV2 assets."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import DEFAULT_CONFIG, PipelineConfig

INVENTORY_SCHEMA = "task256-openlane-v2-inventory/1"
SPLIT_ORDER = {"train": 0, "val": 1}


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def annotation_paths(
    annotation_root: str | Path, split: str, segment_id: str
) -> tuple[Path, ...]:
    directory = Path(annotation_root) / split / segment_id / "info"
    paths = tuple(
        sorted(directory.glob("*-ls.json"), key=lambda path: int(path.name[:-8]))
    )
    if not paths:
        raise FileNotFoundError(f"no OpenLane-V2 lane-segment JSON under {directory}")
    return paths


def timestamp_from_annotation_path(path: Path) -> int:
    if not path.name.endswith("-ls.json"):
        raise ValueError(f"not an OpenLane-V2 lane-segment JSON: {path}")
    return int(path.name[:-8])


def locate_av2_log_root(av2_root: str | Path, split: str, log_id: str) -> Path:
    root = Path(av2_root)
    candidates = (
        root / split / log_id,
        root / "sensor" / split / log_id,
        root / "Argoverse2" / "sensor" / split / log_id,
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"cannot locate AV2 log {split}/{log_id} under {root}")


def camera_frame_paths(
    av2_log_root: str | Path,
    *,
    first_annotation_timestamp_ns: int,
    last_annotation_timestamp_ns: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[Path, ...]:
    directory = Path(av2_log_root) / "sensors" / "cameras" / config.camera_name
    all_paths = tuple(sorted(directory.glob("*.jpg"), key=lambda path: int(path.stem)))
    bounded = tuple(
        path
        for path in all_paths
        if first_annotation_timestamp_ns <= int(path.stem) <= last_annotation_timestamp_ns
    )
    if len(bounded) < 2:
        raise ValueError(f"insufficient bounded front-camera frames in {directory}")
    bounded_timestamps = [int(path.stem) for path in bounded]
    bounded_median_delta = statistics.median(
        right - left
        for left, right in zip(bounded_timestamps, bounded_timestamps[1:])
    )
    source_delta = int(round(1_000_000_000 / config.source_camera_fps))
    output_delta = int(round(1_000_000_000 / config.output_fps))
    if abs(bounded_median_delta - source_delta) <= config.camera_cadence_tolerance_ns:
        selected = bounded[
            config.frame_decimation_phase :: config.frame_decimation_step
        ]
    elif abs(bounded_median_delta - output_delta) <= config.camera_cadence_tolerance_ns:
        # Versioned Task Raw intentionally stores only the already selected frames.
        selected = bounded
    else:
        raise ValueError(
            f"bounded camera cadence {bounded_median_delta} ns is neither official 20Hz nor staged 10fps"
        )
    timestamps = [int(path.stem) for path in selected]
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("camera timestamps must be strictly increasing")
    median_delta = statistics.median(
        right - left for left, right in zip(timestamps, timestamps[1:])
    )
    expected_delta = output_delta
    if abs(median_delta - expected_delta) > config.camera_cadence_tolerance_ns:
        raise ValueError(
            f"selected camera cadence {median_delta} ns is not frozen 10 FPS"
        )
    return selected


def balanced_clip_ranges(
    frame_count: int,
    *,
    minimum: int = DEFAULT_CONFIG.minimum_clip_frames,
    maximum: int = DEFAULT_CONFIG.maximum_clip_frames,
) -> tuple[tuple[int, int], ...]:
    """Cover one selected 10 FPS scene exactly once with balanced 5--8 s clips."""
    if frame_count < minimum:
        return ()
    clip_count = math.ceil(frame_count / maximum)
    base, remainder = divmod(frame_count, clip_count)
    if base < minimum or base + bool(remainder) > maximum:
        raise ValueError(f"cannot balance {frame_count} frames into [{minimum}, {maximum}]")
    result: list[tuple[int, int]] = []
    start = 0
    for index in range(clip_count):
        length = base + (1 if index < remainder else 0)
        result.append((start, start + length))
        start += length
    if start != frame_count:
        raise AssertionError("balanced clip coverage drift")
    return tuple(result)


def scan_scene(
    annotation_root: str | Path,
    av2_root: str | Path | None,
    *,
    split: str,
    segment_id: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    if split not in SPLIT_ORDER:
        raise ValueError("only annotated train/val splits are eligible")
    paths = annotation_paths(annotation_root, split, segment_id)
    log_ids: set[str] = set()
    annotated_count = 0
    lane_observations = 0
    lane_ids: set[str] = set()
    topology_edges: set[tuple[str, str]] = set()
    calibration_digest = hashlib.sha256()
    first_calibration: dict[str, Any] | None = None
    for path in paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("version") != "OpenLaneV2_V2.0":
            raise ValueError(f"unexpected OpenLane-V2 version in {path}")
        if str(document.get("segment_id")) != segment_id:
            raise ValueError(f"segment ID drift in {path}")
        source_id = str(document.get("meta_data", {}).get("source_id", ""))
        if not source_id:
            raise ValueError(f"missing AV2 source_id in {path}")
        log_ids.add(source_id)
        annotation = document.get("annotation")
        if not isinstance(annotation, dict):
            raise ValueError(f"annotated split lacks lane annotations in {path}")
        lanes = annotation.get("lane_segment")
        topology = annotation.get("topology_lsls")
        if not isinstance(lanes, list) or not isinstance(topology, list):
            raise ValueError(f"invalid lane/topology payload in {path}")
        ids = [str(lane["id"]) for lane in lanes]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate lane ID within {path}")
        if len(topology) != len(ids) or any(len(row) != len(ids) for row in topology):
            raise ValueError(f"topology matrix shape drift in {path}")
        for lane in lanes:
            points = np.asarray(lane["centerline"], dtype=np.float64)
            if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 3:
                raise ValueError(f"invalid lane centerline in {path}")
            if np.max(np.abs(points[:, 0])) > 50.0001 or np.max(np.abs(points[:, 1])) > 25.0001:
                raise ValueError(f"lane centerline exceeds official ROI in {path}")
        for i, row in enumerate(topology):
            for j, value in enumerate(row):
                if int(value) not in (0, 1):
                    raise ValueError(f"non-binary topology value in {path}")
                if int(value):
                    topology_edges.add((ids[i], ids[j]))
        lane_ids.update(ids)
        lane_observations += len(lanes)
        annotated_count += 1
        camera = document["sensor"][config.camera_name]
        calibration = {
            "intrinsic": camera["intrinsic"],
            "extrinsic": camera["extrinsic"],
        }
        if first_calibration is None:
            first_calibration = calibration
        else:
            for group in ("intrinsic", "extrinsic"):
                for field in first_calibration[group]:
                    if not np.allclose(
                        np.asarray(first_calibration[group][field], dtype=np.float64),
                        np.asarray(calibration[group][field], dtype=np.float64),
                        atol=1e-9,
                        rtol=0,
                    ):
                        raise ValueError(f"camera calibration drift in {path}")
        calibration_digest.update(
            json.dumps(calibration, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
    if len(log_ids) != 1:
        raise ValueError(f"OpenLane segment maps to multiple AV2 logs: {log_ids}")
    log_id = next(iter(log_ids))
    base_result: dict[str, Any] = {
        "split": split,
        "segment_id": segment_id,
        "av2_log_id": log_id,
        "annotation_frame_count": len(paths),
        "annotated_frame_count": annotated_count,
        "first_annotation_timestamp_ns": timestamp_from_annotation_path(paths[0]),
        "last_annotation_timestamp_ns": timestamp_from_annotation_path(paths[-1]),
        "lane_observation_count": lane_observations,
        "unique_lane_count": len(lane_ids),
        "topology_edge_union_count": len(topology_edges),
        "calibration_manifest_sha256": calibration_digest.hexdigest(),
    }
    if av2_root is None:
        return base_result
    log_root = locate_av2_log_root(av2_root, split, log_id)
    frames = camera_frame_paths(
        log_root,
        first_annotation_timestamp_ns=timestamp_from_annotation_path(paths[0]),
        last_annotation_timestamp_ns=timestamp_from_annotation_path(paths[-1]),
        config=config,
    )
    pose_path = log_root / "city_SE3_egovehicle.feather"
    if not pose_path.is_file():
        raise FileNotFoundError(f"missing AV2 high-frequency ego pose: {pose_path}")
    return {
        **base_result,
        "output_frame_count": len(frames),
        "first_output_timestamp_ns": int(frames[0].stem),
        "last_output_timestamp_ns": int(frames[-1].stem),
    }


def scene_sort_key(row: dict[str, Any]) -> tuple[int, str]:
    split = str(row["split"])
    if split not in SPLIT_ORDER:
        raise ValueError(f"unsupported split: {split}")
    return SPLIT_ORDER[split], str(row["segment_id"])


def build_inventory(
    rows: list[dict[str, Any]],
    *,
    complete_population: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    ordered = sorted((dict(row) for row in rows), key=scene_sort_key)
    keys = [(str(row["split"]), str(row["segment_id"])) for row in ordered]
    log_ids = [str(row["av2_log_id"]) for row in ordered]
    if len(keys) != len(set(keys)) or len(log_ids) != len(set(log_ids)):
        raise ValueError("inventory contains duplicate scene or AV2 log identity")
    split_counts = {
        split: sum(row["split"] == split for row in ordered) for split in SPLIT_ORDER
    }
    candidate_index = 0
    for row in ordered:
        ranges = balanced_clip_ranges(int(row["output_frame_count"]))
        if not ranges:
            raise ValueError(f"eligible scene is shorter than 5 seconds: {row['segment_id']}")
        row["candidate_start_index"] = candidate_index
        row["candidate_count"] = len(ranges)
        candidate_index += len(ranges)
    if complete_population and split_counts != {
        "train": config.train_scene_count,
        "val": config.validation_scene_count,
    }:
        raise ValueError("complete inventory must contain 700 train and 150 val scenes")
    inventory: dict[str, Any] = {
        "schema": INVENTORY_SCHEMA,
        "complete_population": complete_population,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": config.modality,
        },
        "config_sha256": config.digest(),
        "scene_count": len(ordered),
        "split_scene_counts": split_counts,
        "output_frame_count": sum(int(row["output_frame_count"]) for row in ordered),
        "candidate_count": candidate_index,
        "scenes": ordered,
        "inventory_digest": "",
    }
    inventory["inventory_digest"] = canonical_sha256(
        {key: value for key, value in inventory.items() if key != "inventory_digest"}
    )
    return inventory


def validate_inventory(
    inventory: dict[str, Any],
    *,
    require_complete: bool,
    require_raw_identity: bool,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if inventory.get("schema") != INVENTORY_SCHEMA:
        raise ValueError("unsupported Task 256 inventory schema")
    expected = canonical_sha256(
        {key: value for key, value in inventory.items() if key != "inventory_digest"}
    )
    if inventory.get("inventory_digest") != expected:
        raise ValueError("Task 256 inventory digest mismatch")
    if inventory.get("config_sha256") != config.digest():
        raise ValueError("Task 256 inventory/config mismatch")
    rebuilt = build_inventory(
        inventory.get("scenes", []),
        complete_population=bool(inventory.get("complete_population")),
        config=config,
    )
    for field in (
        "complete_population",
        "scene_count",
        "split_scene_counts",
        "output_frame_count",
        "candidate_count",
    ):
        if inventory.get(field) != rebuilt[field]:
            raise ValueError(f"Task 256 inventory field drift: {field}")
    if require_complete and not inventory.get("complete_population"):
        raise ValueError("formal Full generation requires all 850 annotated scenes")
    if require_raw_identity:
        for row in inventory["scenes"]:
            raw = row.get("raw_identity")
            if not isinstance(raw, dict):
                raise ValueError("formal generation lacks scene Raw identity")
            for asset in ("annotation_archive", "pose", "calibration", "camera_manifest"):
                item = raw.get(asset)
                if not isinstance(item, dict) or not all(
                    item.get(field) for field in ("uri", "version_id", "sha256", "bytes")
                ):
                    raise ValueError(f"formal generation lacks versioned Raw {asset}")


def load_inventory(
    path: str | Path,
    *,
    require_complete: bool = False,
    require_raw_identity: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    inventory = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_inventory(
        inventory,
        require_complete=require_complete,
        require_raw_identity=require_raw_identity,
        config=config,
    )
    return inventory


@dataclass(frozen=True)
class Candidate:
    candidate_index: int
    clip_index: int
    frame_start: int
    frame_end_exclusive: int
    row: dict[str, Any]
    annotation_root: Path
    av2_root: Path

    @property
    def split(self) -> str:
        return str(self.row["split"])

    @property
    def segment_id(self) -> str:
        return str(self.row["segment_id"])

    @property
    def av2_log_id(self) -> str:
        return str(self.row["av2_log_id"])

    @property
    def sample_id(self) -> str:
        return f"Task_256_lane_topology_annotation_{self.candidate_index:09d}"

    @property
    def annotation_files(self) -> tuple[Path, ...]:
        return annotation_paths(self.annotation_root, self.split, self.segment_id)

    @property
    def av2_log_root(self) -> Path:
        return locate_av2_log_root(self.av2_root, self.split, self.av2_log_id)

    @property
    def frames(self) -> tuple[Path, ...]:
        frames = camera_frame_paths(
            self.av2_log_root,
            first_annotation_timestamp_ns=int(self.row["first_annotation_timestamp_ns"]),
            last_annotation_timestamp_ns=int(self.row["last_annotation_timestamp_ns"]),
        )
        return frames[self.frame_start : self.frame_end_exclusive]

    @property
    def pose_path(self) -> Path:
        return self.av2_log_root / "city_SE3_egovehicle.feather"

    def source_uri(self, config: PipelineConfig = DEFAULT_CONFIG) -> str:
        return (
            f"{config.raw_s3_prefix}Argoverse2/sensor/{self.split}/"
            f"{self.av2_log_id}/"
        )


def catalog(
    inventory: dict[str, Any],
    *,
    annotation_root: str | Path,
    av2_root: str | Path,
) -> tuple[Candidate, ...]:
    validate_inventory(inventory, require_complete=False, require_raw_identity=False)
    candidates: list[Candidate] = []
    for row in inventory["scenes"]:
        ranges = balanced_clip_ranges(int(row["output_frame_count"]))
        start_index = int(row["candidate_start_index"])
        if int(row["candidate_count"]) != len(ranges):
            raise ValueError("candidate count drift")
        for clip_index, (frame_start, frame_end) in enumerate(ranges):
            candidates.append(
                Candidate(
                    start_index + clip_index,
                    clip_index,
                    frame_start,
                    frame_end,
                    row,
                    Path(annotation_root),
                    Path(av2_root),
                )
            )
    return tuple(candidates)
