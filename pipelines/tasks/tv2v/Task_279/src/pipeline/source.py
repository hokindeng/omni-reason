"""Exact locked source and official annotation audit."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .config import DEFAULT_CONFIG, SAMPLED_FRAME_MAPPING, PipelineConfig


SOURCE_INVENTORY_SCHEMA = "task279-source-inventory/1"
SOURCE_ROLES = ("trajectory_hdf5", "official_sidecar_annotation")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
ETAG = re.compile(r"^[0-9a-f]{32}(?:-[1-9][0-9]*)?$")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class SourceObject:
    role: str
    relative_path: str
    s3_uri: str
    s3_key: str
    version_id: str
    etag: str
    size_bytes: int
    sha256: str

    @classmethod
    def from_record(
        cls,
        value: Any,
        *,
        config: PipelineConfig = DEFAULT_CONFIG,
    ) -> SourceObject:
        expected_fields = {
            "role",
            "relative_path",
            "s3_uri",
            "s3_key",
            "version_id",
            "etag",
            "size_bytes",
            "sha256",
        }
        if not isinstance(value, dict) or set(value) != expected_fields:
            raise ValueError("source inventory object has unexpected fields")
        string_fields = (
            "role",
            "relative_path",
            "s3_uri",
            "s3_key",
            "version_id",
            "etag",
            "sha256",
        )
        if any(
            not isinstance(value[field], str) or not value[field]
            for field in string_fields
        ):
            raise ValueError("source inventory object strings must be non-empty")
        if isinstance(value["size_bytes"], bool) or not isinstance(
            value["size_bytes"], int
        ):
            raise ValueError("source inventory object size_bytes must be an integer")
        record = cls(
            role=value["role"],
            relative_path=value["relative_path"],
            s3_uri=value["s3_uri"],
            s3_key=value["s3_key"],
            version_id=value["version_id"],
            etag=value["etag"],
            size_bytes=value["size_bytes"],
            sha256=value["sha256"],
        )
        expected_identity = {
            "trajectory_hdf5": (
                config.trajectory_raw_relative_path,
                config.expected_size_bytes,
                config.expected_sha256,
            ),
            "official_sidecar_annotation": (
                config.annotation_raw_relative_path,
                config.expected_annotation_size_bytes,
                config.expected_annotation_sha256,
            ),
        }
        if record.role not in expected_identity:
            raise ValueError("source inventory object role is unsupported")
        expected_relative, expected_size, expected_sha256 = expected_identity[
            record.role
        ]
        expected_uri = f"{config.raw_s3_prefix}{expected_relative}"
        expected_key = expected_uri.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
        if (
            record.relative_path != expected_relative
            or record.s3_uri != expected_uri
            or record.s3_key != expected_key
            or record.size_bytes != expected_size
            or record.sha256 != expected_sha256
        ):
            raise ValueError("source inventory object identity is not canonical")
        if (
            record.version_id != record.version_id.strip()
            or record.version_id == "null"
            or len(record.version_id.encode("utf-8")) > 1024
            or any(character.isspace() for character in record.version_id)
            or any(ord(character) < 0x20 for character in record.version_id)
        ):
            raise ValueError("source inventory object VersionId is invalid")
        if not ETAG.fullmatch(record.etag):
            raise ValueError("source inventory object ETag must be canonical and unquoted")
        if not SHA256.fullmatch(record.sha256):
            raise ValueError("source inventory object SHA-256 is invalid")
        return record

    def safe_record(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "relative_path": self.relative_path,
            "s3_uri": self.s3_uri,
            "s3_key": self.s3_key,
            "version_id": self.version_id,
            "etag": self.etag,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class SourceInventory:
    source_revision: str
    objects: tuple[SourceObject, ...]
    source_inventory_sha256: str

    @property
    def object_count(self) -> int:
        return len(self.objects)

    @property
    def source_bytes(self) -> int:
        return sum(item.size_bytes for item in self.objects)

    def object_for_role(self, role: str) -> SourceObject:
        matches = [item for item in self.objects if item.role == role]
        if len(matches) != 1:
            raise ValueError(f"source inventory role is not unique: {role}")
        return matches[0]

    @property
    def trajectory(self) -> SourceObject:
        return self.object_for_role("trajectory_hdf5")

    @property
    def annotation(self) -> SourceObject:
        return self.object_for_role("official_sidecar_annotation")

    def safe_record(
        self, *, config: PipelineConfig = DEFAULT_CONFIG
    ) -> dict[str, Any]:
        return {
            "schema_version": SOURCE_INVENTORY_SCHEMA,
            "task": {
                "id": config.task_id,
                "name": config.task_name,
                "modality": "v2v",
            },
            "source_revision": self.source_revision,
            "object_count": self.object_count,
            "source_bytes": self.source_bytes,
            "objects": [item.safe_record() for item in self.objects],
            "source_inventory_sha256": self.source_inventory_sha256,
        }


def load_source_inventory(
    path: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> SourceInventory:
    config.validate()
    inventory_path = Path(path)
    if (
        not inventory_path.is_file()
        or inventory_path.is_symlink()
        or inventory_path.stat().st_size <= 0
    ):
        raise ValueError(
            "source inventory must be a non-empty regular non-symlink file"
        )
    value = json.loads(inventory_path.read_text(encoding="utf-8"))
    expected_root = {
        "schema_version",
        "task",
        "source_revision",
        "object_count",
        "source_bytes",
        "objects",
        "source_inventory_sha256",
    }
    if not isinstance(value, dict) or set(value) != expected_root:
        raise ValueError("source inventory has unexpected root fields")
    if value["schema_version"] != SOURCE_INVENTORY_SCHEMA:
        raise ValueError("unsupported Task 279 source inventory schema")
    if value["task"] != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }:
        raise ValueError("source inventory task identity mismatch")
    if value["source_revision"] != config.source_revision:
        raise ValueError("source inventory revision mismatch")
    digest = value["source_inventory_sha256"]
    digest_input = dict(value)
    digest_input.pop("source_inventory_sha256")
    if not isinstance(digest, str) or not SHA256.fullmatch(digest):
        raise ValueError("source inventory SHA-256 is invalid")
    if canonical_sha256(digest_input) != digest:
        raise ValueError("source inventory SHA-256 mismatch")
    raw_objects = value["objects"]
    if not isinstance(raw_objects, list) or len(raw_objects) != len(SOURCE_ROLES):
        raise ValueError("source inventory must contain exactly two objects")
    objects = tuple(
        SourceObject.from_record(record, config=config) for record in raw_objects
    )
    if tuple(item.role for item in objects) != SOURCE_ROLES:
        raise ValueError("source inventory objects are not in canonical role order")
    if len({item.s3_key for item in objects}) != len(objects):
        raise ValueError("source inventory contains duplicate S3 keys")
    if (
        isinstance(value["object_count"], bool)
        or not isinstance(value["object_count"], int)
        or value["object_count"] != len(objects)
    ):
        raise ValueError("source inventory object count mismatch")
    source_bytes = sum(item.size_bytes for item in objects)
    if (
        isinstance(value["source_bytes"], bool)
        or not isinstance(value["source_bytes"], int)
        or value["source_bytes"] != source_bytes
    ):
        raise ValueError("source inventory byte total mismatch")
    inventory = SourceInventory(
        source_revision=value["source_revision"],
        objects=objects,
        source_inventory_sha256=digest,
    )
    if inventory.safe_record(config=config) != value:
        raise ValueError("source inventory does not round-trip canonically")
    return inventory


@dataclass(frozen=True)
class SourceAudit:
    size_bytes: int
    sha256: str
    trajectory_length: int
    annotation_id: str
    instruction: str
    annotation_sha256: str
    embedded_instruction_sha256: str
    sidecar_instruction_sha256: str
    embedded_instruction_group: str
    embedded_instruction_attribute: str
    sidecar_instruction_field: str
    timestamp_unique_count: int
    timestamp_duplicate_count: int

    def safe_record(self) -> dict[str, Any]:
        return {
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "trajectory_length": self.trajectory_length,
            "annotation_id": self.annotation_id,
            "instruction_sha256": hashlib.sha256(
                self.instruction.encode("utf-8")
            ).hexdigest(),
            "embedded_instruction": {
                "group": self.embedded_instruction_group,
                "attribute": self.embedded_instruction_attribute,
                "sha256": self.embedded_instruction_sha256,
            },
            "sidecar_instruction": {
                "field": self.sidecar_instruction_field,
                "sha256": self.sidecar_instruction_sha256,
            },
            "instruction_sources_agree": (
                self.embedded_instruction_sha256 == self.sidecar_instruction_sha256
            ),
            "annotation_sha256": self.annotation_sha256,
            "timestamp_unique_count": self.timestamp_unique_count,
            "timestamp_duplicate_count": self.timestamp_duplicate_count,
            "valid": True,
        }


def _trim_instruction(value: Any, *, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be UTF-8 text")
    instruction = value.strip()
    if not instruction:
        raise ValueError(f"{field} is empty")
    return instruction


def _decode_embedded_instruction(value: Any) -> str:
    if isinstance(value, np.ndarray):
        if value.shape != ():
            raise ValueError("embedded HDF5 instruction must be scalar")
        value = value[()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        decoded = value
    elif isinstance(value, bytes):
        try:
            decoded = value.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise ValueError("embedded HDF5 instruction is not valid UTF-8") from error
    else:
        raise ValueError("embedded HDF5 instruction must be scalar UTF-8 text")
    return _trim_instruction(decoded, field="embedded HDF5 instruction")


def _find_annotation(path: Path, config: PipelineConfig) -> tuple[dict[str, Any], str]:
    if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
        raise ValueError("annotation file is missing, empty, or a symlink")
    if path.stat().st_size != config.expected_annotation_size_bytes:
        raise ValueError("official annotation size drifted")
    annotation_sha256 = sha256_file(path)
    if annotation_sha256 != config.expected_annotation_sha256:
        raise ValueError("official annotation SHA-256 drifted")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("official annotation payload must be a list")
    matches = [
        item
        for item in payload
        if isinstance(item, dict)
        and item.get("id") == config.episode_id
        and isinstance(item.get("meta"), dict)
        and item["meta"].get("relative_path") == config.annotation_relative_path
    ]
    if len(matches) != 1:
        raise ValueError("locked annotation record was not uniquely identified")
    record = matches[0]
    meta = record["meta"]
    mapping = record.get("sampled_frame_mapping")
    expected_mapping = {
        str(index): raw for index, raw in enumerate(config.sampled_frame_mapping)
    }
    if mapping != expected_mapping:
        raise ValueError("official sampled-frame mapping drifted")
    if (
        int(meta.get("trajectory_length", -1)) != config.trajectory_length
        or float(meta.get("target_fps", -1)) != config.annotation_fps
    ):
        raise ValueError("official annotation geometry/fps drifted")
    _trim_instruction(meta.get("instruction"), field="official sidecar instruction")
    expected_segments = list(config.expected_segment_ranges)
    segments = record.get("segments")
    if not isinstance(segments, list) or [
        (int(item["start_frame"]), int(item["end_frame"])) for item in segments
    ] != expected_segments:
        raise ValueError("official stage boundaries drifted")
    return record, annotation_sha256


def audit_source(
    hdf5_path: str | Path,
    annotation_path: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> SourceAudit:
    config.validate()
    source = Path(hdf5_path)
    if not source.is_file() or source.is_symlink():
        raise ValueError("source HDF5 must be a regular non-symlink file")
    size = source.stat().st_size
    if size != config.expected_size_bytes:
        raise ValueError("source HDF5 size disagrees with the locked object")
    digest = sha256_file(source)
    if digest != config.expected_sha256:
        raise ValueError("source HDF5 SHA-256 disagrees with the locked object")
    record, annotation_digest = _find_annotation(Path(annotation_path), config)
    sidecar_instruction = _trim_instruction(
        record["meta"]["instruction"], field="official sidecar instruction"
    )

    with h5py.File(source, "r") as handle:
        required = [
            "camera_observations/timestamp",
            config.state_left_path,
            config.state_right_path,
            *[
                f"camera_observations/color_images/{view}"
                for view in config.ordered_views
            ],
        ]
        if any(path not in handle for path in required):
            raise ValueError("source HDF5 is missing a required Task 279 dataset")
        if config.embedded_instruction_group not in handle:
            raise ValueError("source HDF5 is missing the embedded instruction group")
        metadata_group = handle[config.embedded_instruction_group]
        if not isinstance(metadata_group, h5py.Group):
            raise ValueError("source HDF5 embedded instruction parent is not a group")
        if config.embedded_instruction_attribute not in metadata_group.attrs:
            raise ValueError("source HDF5 is missing the embedded instruction attribute")
        embedded_instruction = _decode_embedded_instruction(
            metadata_group.attrs[config.embedded_instruction_attribute]
        )
        for view in config.ordered_views:
            stream = handle[f"camera_observations/color_images/{view}"]
            if len(stream) != config.trajectory_length:
                raise ValueError("camera stream length disagrees with trajectory")
        for state_path in (config.state_left_path, config.state_right_path):
            state = handle[state_path]
            if state.shape != (config.trajectory_length, 6):
                raise ValueError("puppet state shape must be [trajectory, 6]")
            if not np.isfinite(state[:]).all():
                raise ValueError("puppet state contains non-finite values")
        timestamps = np.asarray(handle["camera_observations/timestamp"][:])
        if timestamps.shape != (config.trajectory_length,):
            raise ValueError("camera timestamp shape disagrees with trajectory")
        if np.any(np.diff(timestamps) < 0):
            raise ValueError("camera timestamps move backwards")
        unique_count = int(np.unique(timestamps).size)
    if embedded_instruction != sidecar_instruction:
        raise ValueError(
            "embedded HDF5 and official sidecar instructions disagree after trim"
        )
    embedded_instruction_sha256 = hashlib.sha256(
        embedded_instruction.encode("utf-8")
    ).hexdigest()
    sidecar_instruction_sha256 = hashlib.sha256(
        sidecar_instruction.encode("utf-8")
    ).hexdigest()
    return SourceAudit(
        size_bytes=size,
        sha256=digest,
        trajectory_length=config.trajectory_length,
        annotation_id=config.episode_id,
        instruction=embedded_instruction,
        annotation_sha256=annotation_digest,
        embedded_instruction_sha256=embedded_instruction_sha256,
        sidecar_instruction_sha256=sidecar_instruction_sha256,
        embedded_instruction_group=config.embedded_instruction_group,
        embedded_instruction_attribute=config.embedded_instruction_attribute,
        sidecar_instruction_field=config.sidecar_instruction_field,
        timestamp_unique_count=unique_count,
        timestamp_duplicate_count=config.trajectory_length - unique_count,
    )


def state_at_boundary(
    handle: h5py.File,
    raw_index: int,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[float, ...]:
    if not (0 <= raw_index < config.trajectory_length):
        raise ValueError("state raw index is outside the trajectory")
    left = np.asarray(handle[config.state_left_path][raw_index], dtype=np.float64)
    right = np.asarray(handle[config.state_right_path][raw_index], dtype=np.float64)
    state = np.concatenate([left, right])
    if state.shape != (12,) or not np.isfinite(state).all():
        raise ValueError("boundary state must be a finite 12-vector")
    return tuple(float(value) for value in state)
