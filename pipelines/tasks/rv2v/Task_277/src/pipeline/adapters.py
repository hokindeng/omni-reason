from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    DSEC_ADAPTER_CONTRACT_SHA256,
    DSEC_ADAPTER_VERSION,
    DSEC_INVENTORY_SHA256,
    DSEC_RAW_PREFIX,
    DSEC_SOURCE_ID,
)
from .dsec import render_window as render_dsec_window
from .inventory import (
    DSEC_REQUIRED_TYPES,
    Candidate,
    dsec_record_checksum,
    dsec_record_version_id,
    sha256_file,
)


@dataclass(frozen=True)
class RenderedWindow:
    reference_frames: list[np.ndarray]
    input_frames: list[np.ndarray]
    target_frames: list[np.ndarray]
    source: dict[str, str]
    optional: dict[str, Any]


@dataclass(frozen=True)
class DSECSequence:
    records: dict[str, dict[str, Any]]
    events_h5: Path
    rectify_h5: Path
    images_zip: Path
    timestamps: Path


def _staged_dsec_path(raw_root: Path, source_id: str, record: dict[str, Any]) -> Path:
    relative = Path(record["relative_path"])
    candidates = tuple(
        _native_path(item)
        for item in (raw_root / source_id / relative, raw_root / relative)
    )
    path = next((item for item in candidates if item.is_file()), candidates[0])
    if not path.is_file() or path.stat().st_size != record["exact_bytes"]:
        raise ValueError(
            f"missing or size-mismatched staged DSEC Raw: {relative.as_posix()}"
        )
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"staged DSEC Raw SHA-256 mismatch: {relative.as_posix()}")
    return path


def _native_path(path: Path) -> Path:
    """Make deep Windows Raw paths usable without changing their logical identity."""
    absolute = str(path.resolve())
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        absolute = "\\\\?\\" + absolute
    return Path(absolute)


def _extract_member(archive: Path, member: str, destination: Path) -> None:
    with zipfile.ZipFile(archive) as handle:
        if handle.namelist().count(member) != 1:
            raise ValueError(
                f"archive member identity mismatch: {archive.name}/{member}"
            )
        with handle.open(member) as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target, 8 * 1024 * 1024)


def _validate_calibration(archive: Path) -> str:
    with zipfile.ZipFile(archive) as handle:
        if set(handle.namelist()) != {"cam_to_cam.yaml", "cam_to_lidar.yaml"}:
            raise ValueError(
                f"DSEC calibration archive member mismatch: {archive.name}"
            )
        payload = handle.read("cam_to_cam.yaml")
        text = payload.decode("utf-8")
    required_facts = (
        "camera_type: event",
        "camera_type: frame",
        "camera_location: left",
        "is_rectified: true",
        "resolution:",
    )
    if any(fact not in text for fact in required_facts):
        raise ValueError(f"DSEC calibration schema mismatch: {archive.name}")
    return sha256_file(archive)


class DSECAdapter:
    source_id = DSEC_SOURCE_ID
    adapter_version = DSEC_ADAPTER_VERSION

    @contextmanager
    def open_sequence(
        self,
        records: dict[str, dict[str, Any]],
        raw_root: Path,
        work_root: Path,
    ) -> Iterator[DSECSequence]:
        if set(records) != DSEC_REQUIRED_TYPES:
            raise ValueError("DSEC Raw object inventory is incomplete")
        paths = {
            kind: _staged_dsec_path(raw_root, self.source_id, record)
            for kind, record in records.items()
        }
        _validate_calibration(paths["calibration.zip"])
        with tempfile.TemporaryDirectory(prefix="task277-dsec-", dir=work_root) as name:
            temporary = Path(name)
            events_h5 = temporary / "events.h5"
            rectify_h5 = temporary / "rectify_map.h5"
            _extract_member(paths["events_left.zip"], "events.h5", events_h5)
            _extract_member(paths["events_left.zip"], "rectify_map.h5", rectify_h5)
            yield DSECSequence(
                records=records,
                events_h5=events_h5,
                rectify_h5=rectify_h5,
                images_zip=paths["images_rectified_left.zip"],
                timestamps=paths["image_timestamps.txt"],
            )

    def render(self, candidate: Candidate, source: DSECSequence) -> RenderedWindow:
        if candidate.reference_range is None or candidate.target_range is None:
            raise ValueError("DSEC candidate is missing frame ranges")
        reference_frames, input_frames, target_frames, window = render_dsec_window(
            source.events_h5,
            source.rectify_h5,
            source.images_zip,
            source.timestamps,
            candidate.target_range[0],
        )
        records = source.records
        calibration_identity = records["calibration.zip"]["sha256"]
        return RenderedWindow(
            reference_frames=reference_frames,
            input_frames=input_frames,
            target_frames=target_frames,
            source={
                "dataset": candidate.source_dataset,
                "split": candidate.split,
                "sample_id": candidate.source_sample_id,
                "uri": DSEC_RAW_PREFIX + candidate.sequence + "/",
            },
            optional={
                "source_dataset": candidate.source_dataset,
                "source_namespace": candidate.source_id,
                "sequence": candidate.sequence,
                "source_family": candidate.source_family,
                "source_local_ordinal": candidate.source_local_ordinal,
                "combined_ordinal": candidate.ordinal,
                "adapter_version": self.adapter_version,
                "adapter_semantic_contract_sha256": DSEC_ADAPTER_CONTRACT_SHA256,
                "camera_pair": "DSEC left Event + left RGB",
                "calibration_identity": calibration_identity,
                "baseline_provenance": {
                    "description": "DSEC calibrated adjacent Event/RGB rig",
                    "approximate_baseline_m": 0.045,
                },
                "native_fps": {"rgb": 20.0, "event": "asynchronous"},
                "native_resolution": {
                    "rgb": [1440, 1080],
                    "event": [640, 480],
                },
                "resampling_policy": "native 20 FPS RGB timestamps; no temporal resampling",
                "reference_range": {
                    "source_frame_start": candidate.reference_range[0],
                    "source_frame_end_inclusive": candidate.reference_range[1],
                    "last_timestamp_us": window["reference_timestamp_end_us"],
                },
                "target_range": {
                    "source_frame_start": candidate.target_range[0],
                    "source_frame_end_inclusive": candidate.target_range[1],
                    "first_timestamp_us": window["timestamp_start_us"],
                    "last_timestamp_us": window["timestamp_end_us"],
                },
                "event_temporal_identity": {
                    "policy": "81 x [selected DSEC RGB timestamp, +50000us)",
                    "window_us": 50_000,
                    "window_count": 81,
                    "first_window_start_us": window["timestamp_start_us"],
                    "last_window_start_us": window["timestamp_end_us"],
                    "required_end_us": window["required_event_end_us"],
                    "event_first_global_us": window["event_first_global_us"],
                    "event_last_global_us": window["event_last_global_us"],
                    "event_count_min": window["event_count_min"],
                    "event_count_max": window["event_count_max"],
                    "event_count_total": window["event_count_total"],
                    "coverage": window["event_temporal_coverage"],
                },
                "reference_target_overlap_frames": 0,
                "spatial_policy": {
                    "rgb": "official rectified 1440x1080 full-frame resize to 640x480; no crop",
                    "event": "official rectify_map.h5 rectification to 640x480",
                    "cross_camera_warp": False,
                    "parallax_expected": True,
                    "pixel_aligned": False,
                },
                "source_inventory_sha256": DSEC_INVENTORY_SHA256,
                "raw_objects": {
                    kind: {
                        "uri": record["s3_uri"],
                        "key": record["s3_key"],
                        "version_id": dsec_record_version_id(record),
                        "bytes": record["exact_bytes"],
                        "sha256": record["sha256"],
                        "checksum_sha256": dsec_record_checksum(record),
                    }
                    for kind, record in sorted(records.items())
                },
            },
        )
