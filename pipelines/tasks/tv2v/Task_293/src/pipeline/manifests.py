"""Digest-bound source and candidate manifests for Task 293.

The assignment intentionally leaves upstream data revision, candidate count, and
candidate order blank.  This module therefore validates explicitly supplied
artifacts and never discovers or silently sorts formal candidates.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .config import (
    ALLOWED_FORMAL_CANDIDATE_INVENTORY_SHA256S,
    ALLOWED_FORMAL_SOURCE_MANIFEST_SHA256S,
    CANDIDATE_INVENTORY_SCHEMA,
    DEFAULT_CONFIG,
    SOURCE_MANIFEST_SCHEMA,
    PipelineConfig,
)


SHA256 = re.compile(r"^[0-9a-f]{64}$")
REVISION = re.compile(r"^[0-9a-f]{40}$")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def ordered_json_bytes(value: Any) -> bytes:
    """Serialize a schema-ordered artifact without changing its key order."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def loads_unique_json(text: str, *, label: str) -> Any:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"{label} contains duplicate key {key!r}")
            result[key] = item
        return result

    try:
        return json.loads(text, object_pairs_hook=unique_object)
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON") from error


def _load_regular_json(path: str | Path, *, label: str) -> Any:
    source = Path(path)
    if not source.is_file() or source.is_symlink() or source.stat().st_size <= 0:
        raise ValueError(f"{label} must be a non-empty regular non-symlink file")
    try:
        return loads_unique_json(source.read_text(encoding="utf-8"), label=label)
    except UnicodeDecodeError as error:
        raise ValueError(f"{label} is not valid UTF-8 JSON") from error


def _object(value: Any, keys: tuple[str, ...], *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or tuple(value) != keys:
        raise ValueError(f"{label} must use exactly this key order: {', '.join(keys)}")
    return value


def _string(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
    ):
        raise ValueError(f"{label} must be a non-empty trimmed string")
    return value


def _integer(value: Any, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _finite(value: Any, *, label: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        raise ValueError(f"{label} is outside the supported finite range")
    return result


def _digest(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _safe_relative(value: Any, *, label: str) -> str:
    path = _string(value, label=label)
    parsed = Path(path)
    if parsed.is_absolute() or parsed.name in {"", ".", ".."} or ".." in parsed.parts:
        raise ValueError(f"{label} must be a safe relative path")
    return path


def _hdf5_path(value: Any, *, label: str) -> str:
    path = _string(value, label=label)
    if not path.startswith("/") or path == "/" or "//" in path:
        raise ValueError(f"{label} must be an absolute HDF5 dataset path")
    return path


def _json_pointer(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or value != value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be an RFC 6901 JSON pointer")
    pointer = value
    if pointer and not pointer.startswith("/"):
        raise ValueError(
            f"{label} must be the root pointer or an absolute RFC 6901 pointer"
        )
    return pointer


def _safe_uri(value: Any, *, schemes: tuple[str, ...], label: str) -> str:
    uri = _string(value, label=label)
    parsed = urlsplit(uri)
    if (
        parsed.scheme not in schemes
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or "?" in uri
        or "#" in uri
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            f"{label} must be a credential-free immutable URI without query/fragment"
        )
    return uri


def _validate_hf_episode_uri(
    uri: str,
    *,
    data_revision: str,
    config: PipelineConfig,
) -> None:
    parsed = urlsplit(uri)
    if parsed.scheme != "https":
        return
    if not uri.startswith("https://"):
        raise ValueError(
            "nonformal HTTPS episode source must use a canonical lowercase scheme"
        )
    if any(ord(character) < 33 or ord(character) > 126 for character in uri):
        raise ValueError(
            "nonformal HTTPS episode source must use printable ASCII URI syntax"
        )
    prefix = f"/datasets/{config.source_repository}/resolve/{data_revision}/"
    if parsed.netloc != "huggingface.co" or not parsed.path.startswith(prefix):
        raise ValueError(
            "nonformal HTTPS episode source must use the frozen Hugging Face "
            "repository and exact data revision"
        )
    member = parsed.path[len(prefix) :]
    if (
        not member
        or member.startswith("/")
        or member.endswith("/")
        or "//" in member
        or "\\" in member
        or "%" in member
        or any(part in {"", ".", ".."} for part in member.split("/"))
        or re.fullmatch(r"[A-Za-z0-9._~!$&'()*+,;=:@/-]+", member) is None
    ):
        raise ValueError(
            "nonformal HTTPS episode source must name one canonical safe member"
        )


@dataclass(frozen=True)
class FileIdentity:
    relative_path: str
    size_bytes: int
    sha256: str
    container_uri: str
    container_sha256: str
    member_name: str

    @classmethod
    def from_record(cls, value: Any, *, label: str) -> "FileIdentity":
        record = _object(
            value,
            (
                "relative_path",
                "size_bytes",
                "sha256",
                "container_uri",
                "container_sha256",
                "member_name",
            ),
            label=label,
        )
        uri = _safe_uri(
            record["container_uri"],
            schemes=("s3", "https", "hf", "generator"),
            label=f"{label}.container_uri",
        )
        return cls(
            relative_path=_safe_relative(
                record["relative_path"], label=f"{label}.relative_path"
            ),
            size_bytes=_integer(
                record["size_bytes"], label=f"{label}.size_bytes", minimum=1
            ),
            sha256=_digest(record["sha256"], label=f"{label}.sha256"),
            container_uri=uri,
            container_sha256=_digest(
                record["container_sha256"], label=f"{label}.container_sha256"
            ),
            member_name=_safe_relative(
                record["member_name"], label=f"{label}.member_name"
            ),
        )

    def safe_record(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "container_uri": self.container_uri,
            "container_sha256": self.container_sha256,
            "member_name": self.member_name,
        }


@dataclass(frozen=True)
class CameraSpec:
    file: FileIdentity
    fps: float
    frame_count: int
    width: int
    height: int

    @classmethod
    def from_record(cls, value: Any, *, label: str) -> "CameraSpec":
        record = _object(
            value,
            ("file", "fps", "frame_count", "width", "height"),
            label=label,
        )
        return cls(
            file=FileIdentity.from_record(record["file"], label=f"{label}.file"),
            fps=_finite(record["fps"], label=f"{label}.fps", minimum=0.001),
            frame_count=_integer(
                record["frame_count"], label=f"{label}.frame_count", minimum=1
            ),
            width=_integer(record["width"], label=f"{label}.width", minimum=1),
            height=_integer(record["height"], label=f"{label}.height", minimum=1),
        )

    def safe_record(self) -> dict[str, Any]:
        return {
            "file": self.file.safe_record(),
            "fps": self.fps,
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class UnconditionedStateSpec:
    name: str
    dataset: str
    dtype: str
    max_delta: float

    @classmethod
    def from_record(cls, value: Any, *, label: str) -> "UnconditionedStateSpec":
        record = _object(value, ("name", "dataset", "dtype", "max_delta"), label=label)
        return cls(
            name=_string(record["name"], label=f"{label}.name"),
            dataset=_hdf5_path(record["dataset"], label=f"{label}.dataset"),
            dtype=_string(record["dtype"], label=f"{label}.dtype"),
            max_delta=_finite(
                record["max_delta"], label=f"{label}.max_delta", minimum=0.0
            ),
        )

    def safe_record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dataset": self.dataset,
            "dtype": self.dtype,
            "max_delta": self.max_delta,
        }


@dataclass(frozen=True)
class ProprioSpec:
    file: FileIdentity
    timestamp_dataset: str
    timestamp_dtype: str
    timestamp_unit: str
    state_dataset: str
    state_dtype: str
    action_dataset: str
    action_dtype: str
    action_index_dataset: str
    action_index_dtype: str
    action_index_mode: str
    action_timestamp_mode: str
    action_semantics: str
    state_action_relationship_evidence_sha256: str
    state_feature_order: tuple[str, ...]
    state_units: tuple[str, ...]
    action_feature_order: tuple[str, ...]
    action_units: tuple[str, ...]
    unconditioned_state_datasets: tuple[UnconditionedStateSpec, ...]

    @classmethod
    def from_record(
        cls,
        value: Any,
        *,
        label: str,
        config: PipelineConfig = DEFAULT_CONFIG,
    ) -> "ProprioSpec":
        record = _object(
            value,
            (
                "file",
                "timestamp_dataset",
                "timestamp_dtype",
                "timestamp_unit",
                "state_dataset",
                "state_dtype",
                "action_dataset",
                "action_dtype",
                "action_index_dataset",
                "action_index_dtype",
                "action_index_mode",
                "action_timestamp_mode",
                "action_semantics",
                "state_action_relationship_evidence_sha256",
                "state_feature_order",
                "state_units",
                "action_feature_order",
                "action_units",
                "unconditioned_state_datasets",
            ),
            label=label,
        )
        mode = _string(record["action_index_mode"], label=f"{label}.action_index_mode")
        if mode != "frame-aligned-released-trajectory":
            raise ValueError(
                "Task 293 v0.3 accepts only the frame-aligned released joint-action "
                "trajectory; sparse control-send indices are audit metadata, not a "
                "zero-order-hold recipe"
            )
        timestamp_unit = _string(
            record["timestamp_unit"], label=f"{label}.timestamp_unit"
        )
        if timestamp_unit not in {"ns", "s"}:
            raise ValueError(f"{label}.timestamp_unit must be ns or s")
        action_timestamp_mode = _string(
            record["action_timestamp_mode"],
            label=f"{label}.action_timestamp_mode",
        )
        if action_timestamp_mode != "frame-timestamp":
            raise ValueError(f"{label}.action_timestamp_mode is unsupported")
        action_semantics = _string(
            record["action_semantics"], label=f"{label}.action_semantics"
        )
        if action_semantics != "released-joint-position-action-equals-state":
            raise ValueError(f"{label}.action_semantics is unsupported")

        def feature_list(field: str, expected: int) -> tuple[str, ...]:
            raw = record[field]
            if not isinstance(raw, list) or len(raw) != expected:
                raise ValueError(
                    f"{label}.{field} must contain exactly {expected} entries"
                )
            result = tuple(
                _string(item, label=f"{label}.{field}[{index}]")
                for index, item in enumerate(raw)
            )
            if field.endswith("feature_order") and len(set(result)) != len(result):
                raise ValueError(f"{label}.{field} contains duplicate features")
            return result

        raw_unconditioned = record["unconditioned_state_datasets"]
        if not isinstance(raw_unconditioned, list) or not raw_unconditioned:
            raise ValueError(
                f"{label}.unconditioned_state_datasets must explicitly cover "
                "controls not represented by the joint-action trajectory"
            )
        unconditioned = tuple(
            UnconditionedStateSpec.from_record(
                item, label=f"{label}.unconditioned_state_datasets[{index}]"
            )
            for index, item in enumerate(raw_unconditioned)
        )
        required_controls = {"head", "robot", "waist"}
        if (
            len(unconditioned) != len(required_controls)
            or {item.name for item in unconditioned} != required_controls
        ):
            raise ValueError(
                f"{label}.unconditioned_state_datasets must cover exactly "
                "head,robot,waist"
            )
        unconditioned_paths = [item.dataset for item in unconditioned]
        reserved_paths = {
            record["timestamp_dataset"],
            record["state_dataset"],
            record["action_dataset"],
            record["action_index_dataset"],
        }
        forbidden_paths = reserved_paths
        if len(set(unconditioned_paths)) != len(unconditioned_paths) or any(
            path in forbidden_paths for path in unconditioned_paths
        ):
            raise ValueError(
                f"{label}.unconditioned_state_datasets must use three distinct, "
                "non-state/action dataset paths"
            )
        return cls(
            file=FileIdentity.from_record(record["file"], label=f"{label}.file"),
            timestamp_dataset=_hdf5_path(
                record["timestamp_dataset"], label=f"{label}.timestamp_dataset"
            ),
            timestamp_dtype=_string(
                record["timestamp_dtype"], label=f"{label}.timestamp_dtype"
            ),
            timestamp_unit=timestamp_unit,
            state_dataset=_hdf5_path(
                record["state_dataset"], label=f"{label}.state_dataset"
            ),
            state_dtype=_string(record["state_dtype"], label=f"{label}.state_dtype"),
            action_dataset=_hdf5_path(
                record["action_dataset"], label=f"{label}.action_dataset"
            ),
            action_dtype=_string(record["action_dtype"], label=f"{label}.action_dtype"),
            action_index_dataset=_hdf5_path(
                record["action_index_dataset"], label=f"{label}.action_index_dataset"
            ),
            action_index_dtype=_string(
                record["action_index_dtype"], label=f"{label}.action_index_dtype"
            ),
            action_index_mode=mode,
            action_timestamp_mode=action_timestamp_mode,
            action_semantics=action_semantics,
            state_action_relationship_evidence_sha256=_digest(
                record["state_action_relationship_evidence_sha256"],
                label=f"{label}.state_action_relationship_evidence_sha256",
            ),
            state_feature_order=feature_list("state_feature_order", config.state_dim),
            state_units=feature_list("state_units", config.state_dim),
            action_feature_order=feature_list(
                "action_feature_order", config.action_dim
            ),
            action_units=feature_list("action_units", config.action_dim),
            unconditioned_state_datasets=unconditioned,
        )

    def safe_record(self) -> dict[str, Any]:
        return {
            "file": self.file.safe_record(),
            "timestamp_dataset": self.timestamp_dataset,
            "timestamp_dtype": self.timestamp_dtype,
            "timestamp_unit": self.timestamp_unit,
            "state_dataset": self.state_dataset,
            "state_dtype": self.state_dtype,
            "action_dataset": self.action_dataset,
            "action_dtype": self.action_dtype,
            "action_index_dataset": self.action_index_dataset,
            "action_index_dtype": self.action_index_dtype,
            "action_index_mode": self.action_index_mode,
            "action_timestamp_mode": self.action_timestamp_mode,
            "action_semantics": self.action_semantics,
            "state_action_relationship_evidence_sha256": (
                self.state_action_relationship_evidence_sha256
            ),
            "state_feature_order": list(self.state_feature_order),
            "state_units": list(self.state_units),
            "action_feature_order": list(self.action_feature_order),
            "action_units": list(self.action_units),
            "unconditioned_state_datasets": [
                item.safe_record() for item in self.unconditioned_state_datasets
            ],
        }


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    task_id: str
    task_catalog_record_sha256: str
    task_info_file: FileIdentity
    task_info_record_pointer: str
    task_info_record_sha256: str
    source_uri: str
    split: str
    catalog_end_effector: str
    frame_count: int
    cameras: tuple[tuple[str, CameraSpec], ...]
    proprio: ProprioSpec

    @classmethod
    def from_record(
        cls,
        value: Any,
        *,
        label: str,
        config: PipelineConfig = DEFAULT_CONFIG,
    ) -> "EpisodeSpec":
        record = _object(
            value,
            (
                "episode_id",
                "task_id",
                "task_catalog_record_sha256",
                "task_info_file",
                "task_info_record_pointer",
                "task_info_record_sha256",
                "source_uri",
                "split",
                "catalog_end_effector",
                "frame_count",
                "cameras",
                "proprio",
            ),
            label=label,
        )
        source_uri = _safe_uri(
            record["source_uri"],
            schemes=("s3", "https", "generator"),
            label=f"{label}.source_uri",
        )
        end_effector = _string(
            record["catalog_end_effector"], label=f"{label}.catalog_end_effector"
        )
        if end_effector != "grippers":
            raise ValueError("Task 293 accepts only Task Catalog end-effector=grippers")
        frame_count = _integer(
            record["frame_count"],
            label=f"{label}.frame_count",
            minimum=config.input_frames + config.target_frames,
        )
        raw_cameras = record["cameras"]
        if (
            not isinstance(raw_cameras, dict)
            or tuple(raw_cameras) != config.ordered_views
        ):
            raise ValueError(
                f"{label}.cameras must use exact head,left_wrist,right_wrist order"
            )
        cameras = tuple(
            (
                view,
                CameraSpec.from_record(
                    raw_cameras[view], label=f"{label}.cameras.{view}"
                ),
            )
            for view in config.ordered_views
        )
        for view, camera in cameras:
            if abs(camera.fps - config.rate_hz) > 1e-9:
                raise ValueError(f"{label}.cameras.{view} is not exactly 30 Hz")
            if camera.frame_count != frame_count:
                raise ValueError(f"{label}.cameras.{view} frame count mismatch")
        geometries = {(item.width, item.height) for _, item in cameras}
        if len(geometries) != 1:
            raise ValueError(f"{label} camera geometry is not synchronized")
        relative_paths = [item.file.relative_path for _, item in cameras]
        if len(relative_paths) != len(set(relative_paths)):
            raise ValueError(f"{label} reuses one file for multiple camera views")
        native_members = [
            (
                item.file.container_uri,
                item.file.container_sha256,
                item.file.member_name,
            )
            for _, item in cameras
        ]
        if len(native_members) != len(set(native_members)):
            raise ValueError(
                f"{label} reuses one native member for multiple camera views"
            )
        payload_digests = [item.file.sha256 for _, item in cameras]
        if len(payload_digests) != len(set(payload_digests)):
            raise ValueError(
                f"{label} reuses identical video bytes for multiple camera views"
            )
        return cls(
            episode_id=_string(record["episode_id"], label=f"{label}.episode_id"),
            task_id=_string(record["task_id"], label=f"{label}.task_id"),
            task_catalog_record_sha256=_digest(
                record["task_catalog_record_sha256"],
                label=f"{label}.task_catalog_record_sha256",
            ),
            task_info_file=FileIdentity.from_record(
                record["task_info_file"], label=f"{label}.task_info_file"
            ),
            task_info_record_pointer=_json_pointer(
                record["task_info_record_pointer"],
                label=f"{label}.task_info_record_pointer",
            ),
            task_info_record_sha256=_digest(
                record["task_info_record_sha256"],
                label=f"{label}.task_info_record_sha256",
            ),
            source_uri=source_uri,
            split=_string(record["split"], label=f"{label}.split"),
            catalog_end_effector=end_effector,
            frame_count=frame_count,
            cameras=cameras,
            proprio=ProprioSpec.from_record(
                record["proprio"], label=f"{label}.proprio", config=config
            ),
        )

    @property
    def camera_map(self) -> dict[str, CameraSpec]:
        return dict(self.cameras)

    def safe_record(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "task_catalog_record_sha256": self.task_catalog_record_sha256,
            "task_info_file": self.task_info_file.safe_record(),
            "task_info_record_pointer": self.task_info_record_pointer,
            "task_info_record_sha256": self.task_info_record_sha256,
            "source_uri": self.source_uri,
            "split": self.split,
            "catalog_end_effector": self.catalog_end_effector,
            "frame_count": self.frame_count,
            "cameras": {view: item.safe_record() for view, item in self.cameras},
            "proprio": self.proprio.safe_record(),
        }

    @property
    def record_sha256(self) -> str:
        return canonical_sha256(self.safe_record())


@dataclass(frozen=True)
class SourceManifest:
    scope: str
    formal_ready: bool
    formal_blockers: tuple[str, ...]
    data_revision: str
    gated_access_verified: bool
    gated_access_evidence_sha256: str | None
    privacy_status: str
    privacy_evidence_sha256: str | None
    task_catalog_upstream_file: FileIdentity
    task_catalog_export_file: FileIdentity
    episodes: tuple[EpisodeSpec, ...]
    source_manifest_sha256: str

    @classmethod
    def from_record(
        cls,
        value: Any,
        *,
        require_formal: bool = False,
        config: PipelineConfig = DEFAULT_CONFIG,
    ) -> "SourceManifest":
        record = _object(
            value,
            (
                "schema_version",
                "task",
                "scope",
                "formal_ready",
                "formal_blockers",
                "source",
                "episode_count",
                "episodes",
                "source_manifest_sha256",
            ),
            label="source manifest",
        )
        if record["schema_version"] != SOURCE_MANIFEST_SCHEMA:
            raise ValueError("unsupported Task 293 source manifest schema")
        task = _object(
            record["task"], ("id", "name", "modality"), label="source manifest.task"
        )
        if task != {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        }:
            raise ValueError("source manifest task identity mismatch")
        source = _object(
            record["source"],
            (
                "dataset",
                "repository",
                "data_revision",
                "code_repository",
                "code_revision",
                "license",
                "gated_access_verified",
                "gated_access_evidence_sha256",
                "privacy_status",
                "privacy_evidence_sha256",
                "task_catalog_upstream_file",
                "task_catalog_export_file",
            ),
            label="source manifest.source",
        )
        if (
            source["dataset"],
            source["repository"],
            source["code_repository"],
            source["code_revision"],
            source["license"],
        ) != (
            config.source_dataset,
            config.source_repository,
            config.source_code_repository,
            config.source_code_revision,
            config.source_license,
        ):
            raise ValueError(
                "source manifest does not match the frozen AgiBot provenance"
            )
        data_revision = _string(
            source["data_revision"], label="source manifest.source.data_revision"
        )
        if not REVISION.fullmatch(data_revision):
            raise ValueError(
                "AgiBot data_revision must be an exact 40-character commit"
            )
        gated = source["gated_access_verified"]
        if not isinstance(gated, bool):
            raise ValueError("gated_access_verified must be boolean")
        access_evidence = source["gated_access_evidence_sha256"]
        if gated:
            access_evidence = _digest(
                access_evidence,
                label="source manifest.source.gated_access_evidence_sha256",
            )
        elif access_evidence is not None:
            raise ValueError("unverified gated access cannot carry approval evidence")
        privacy_status = _string(
            source["privacy_status"], label="source manifest.source.privacy_status"
        )
        if privacy_status not in {"pending", "approved", "synthetic-test-only"}:
            raise ValueError("source manifest privacy_status is unsupported")
        privacy_evidence = source["privacy_evidence_sha256"]
        if privacy_status == "approved":
            privacy_evidence = _digest(
                privacy_evidence,
                label="source manifest.source.privacy_evidence_sha256",
            )
        elif privacy_evidence is not None:
            raise ValueError(
                "non-approved privacy status cannot carry approval evidence"
            )
        formal_ready = record["formal_ready"]
        if not isinstance(formal_ready, bool):
            raise ValueError("source manifest formal_ready must be boolean")
        blockers_raw = record["formal_blockers"]
        if not isinstance(blockers_raw, list):
            raise ValueError("source manifest formal_blockers must be a list")
        blockers = tuple(
            _string(item, label=f"source manifest.formal_blockers[{index}]")
            for index, item in enumerate(blockers_raw)
        )
        if len(set(blockers)) != len(blockers):
            raise ValueError("source manifest formal_blockers contains duplicates")
        if formal_ready != (gated and privacy_status == "approved" and not blockers):
            raise ValueError(
                "source manifest formal readiness is internally inconsistent"
            )
        episodes_raw = record["episodes"]
        if not isinstance(episodes_raw, list) or not episodes_raw:
            raise ValueError("source manifest episodes must be non-empty")
        count = _integer(
            record["episode_count"], label="source manifest.episode_count", minimum=1
        )
        if count != len(episodes_raw):
            raise ValueError("source manifest episode_count mismatch")
        episodes = tuple(
            EpisodeSpec.from_record(
                item, label=f"source manifest.episodes[{index}]", config=config
            )
            for index, item in enumerate(episodes_raw)
        )
        if len({item.episode_id for item in episodes}) != len(episodes):
            raise ValueError("source manifest contains duplicate episode IDs")
        for episode in episodes:
            _validate_hf_episode_uri(
                episode.source_uri,
                data_revision=data_revision,
                config=config,
            )

        def schema_signature(episode: EpisodeSpec) -> tuple[Any, ...]:
            proprio = episode.proprio
            return (
                tuple(
                    (view, camera.fps, camera.width, camera.height)
                    for view, camera in episode.cameras
                ),
                proprio.timestamp_dataset,
                proprio.timestamp_dtype,
                proprio.timestamp_unit,
                proprio.state_dataset,
                proprio.state_dtype,
                proprio.state_feature_order,
                proprio.state_units,
                proprio.action_dataset,
                proprio.action_dtype,
                proprio.action_index_dataset,
                proprio.action_index_dtype,
                proprio.action_index_mode,
                proprio.action_timestamp_mode,
                proprio.action_semantics,
                proprio.action_feature_order,
                proprio.action_units,
                tuple(
                    (item.name, item.dataset, item.dtype, item.max_delta)
                    for item in proprio.unconditioned_state_datasets
                ),
            )

        if len({schema_signature(item) for item in episodes}) != 1:
            raise ValueError(
                "source manifest mixes camera/state/action schemas across episodes"
            )
        if (
            require_formal
            and formal_ready
            and any(not item.source_uri.startswith("s3://") for item in episodes)
        ):
            raise ValueError("formal source episodes must use immutable Raw s3:// URIs")
        observed_digest = _digest(
            record["source_manifest_sha256"], label="source manifest digest"
        )
        unsigned = dict(record)
        unsigned.pop("source_manifest_sha256")
        if canonical_sha256(unsigned) != observed_digest:
            raise ValueError("source manifest digest mismatch")
        if require_formal and not formal_ready:
            raise ValueError("source manifest is not formal-ready")
        if (
            require_formal
            and observed_digest not in ALLOWED_FORMAL_SOURCE_MANIFEST_SHA256S
        ):
            raise ValueError(
                "formal source use is hard-disabled until a reviewed real-source "
                "manifest digest is pinned in code"
            )
        return cls(
            scope=_string(record["scope"], label="source manifest.scope"),
            formal_ready=formal_ready,
            formal_blockers=blockers,
            data_revision=data_revision,
            gated_access_verified=gated,
            gated_access_evidence_sha256=access_evidence,
            privacy_status=privacy_status,
            privacy_evidence_sha256=privacy_evidence,
            task_catalog_upstream_file=FileIdentity.from_record(
                source["task_catalog_upstream_file"],
                label="source manifest.source.task_catalog_upstream_file",
            ),
            task_catalog_export_file=FileIdentity.from_record(
                source["task_catalog_export_file"],
                label="source manifest.source.task_catalog_export_file",
            ),
            episodes=episodes,
            source_manifest_sha256=observed_digest,
        )

    @property
    def episode_map(self) -> dict[str, EpisodeSpec]:
        return {item.episode_id: item for item in self.episodes}


@dataclass(frozen=True)
class InstructionSource:
    kind: str
    text_pointer: str
    start_pointer: str | None
    end_pointer: str | None
    end_semantics: str

    @classmethod
    def from_record(cls, value: Any, *, label: str) -> "InstructionSource":
        record = _object(
            value,
            (
                "kind",
                "text_pointer",
                "start_pointer",
                "end_pointer",
                "end_semantics",
            ),
            label=label,
        )
        kind = _string(record["kind"], label=f"{label}.kind")
        if kind not in {"action_config", "task_name"}:
            raise ValueError(f"{label}.kind is unsupported")
        text_pointer = _json_pointer(
            record["text_pointer"], label=f"{label}.text_pointer"
        )
        if kind == "action_config":
            start_pointer = _json_pointer(
                record["start_pointer"], label=f"{label}.start_pointer"
            )
            end_pointer = _json_pointer(
                record["end_pointer"], label=f"{label}.end_pointer"
            )
            semantics = _string(record["end_semantics"], label=f"{label}.end_semantics")
            if semantics not in {"inclusive", "exclusive"}:
                raise ValueError(f"{label}.end_semantics is unsupported")
            pointers = (text_pointer, start_pointer, end_pointer)
            parents = {pointer.rsplit("/", 1)[0] for pointer in pointers}
            leaves = tuple(pointer.rsplit("/", 1)[-1] for pointer in pointers)
            parent = next(iter(parents)) if len(parents) == 1 else ""
            if re.fullmatch(
                r"/label_info/action_config/(?:0|[1-9][0-9]*)",
                parent,
            ) is None or leaves != ("action_text", "start_frame", "end_frame"):
                raise ValueError(
                    "action_config instruction pointers must bind text and "
                    "bounds from one source segment"
                )
        else:
            if record["start_pointer"] is not None or record["end_pointer"] is not None:
                raise ValueError("task_name instruction cannot declare frame pointers")
            if record["end_semantics"] != "episode":
                raise ValueError("task_name instruction end_semantics must be episode")
            if text_pointer != "/task_name":
                raise ValueError("task_name instruction must use /task_name")
            start_pointer = end_pointer = None
            semantics = "episode"
        return cls(kind, text_pointer, start_pointer, end_pointer, semantics)

    def safe_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text_pointer": self.text_pointer,
            "start_pointer": self.start_pointer,
            "end_pointer": self.end_pointer,
            "end_semantics": self.end_semantics,
        }


@dataclass(frozen=True)
class Candidate:
    index: int
    sample_id: str
    episode_id: str
    boundary_frame: int
    split: str
    selection_stratum: str
    instruction_source: InstructionSource

    @classmethod
    def from_record(
        cls,
        value: Any,
        *,
        episode_map: dict[str, EpisodeSpec],
        config: PipelineConfig = DEFAULT_CONFIG,
    ) -> "Candidate":
        record = _object(
            value,
            (
                "index",
                "sample_id",
                "episode_id",
                "boundary_frame",
                "split",
                "selection_stratum",
                "instruction_source",
            ),
            label="candidate",
        )
        index = _integer(record["index"], label="candidate.index")
        sample_id = _string(record["sample_id"], label="candidate.sample_id")
        if sample_id != config.sample_id(index):
            raise ValueError("candidate sample_id does not match its frozen ordinal")
        episode_id = _string(record["episode_id"], label="candidate.episode_id")
        episode = episode_map.get(episode_id)
        if episode is None:
            raise ValueError("candidate episode is absent from source manifest")
        boundary = _integer(record["boundary_frame"], label="candidate.boundary_frame")
        if boundary < config.input_frames - 1:
            raise ValueError(
                f"candidate lacks the complete {config.input_frames}-frame Input history"
            )
        if boundary + config.target_frames >= episode.frame_count:
            raise ValueError(
                f"candidate lacks the complete {config.target_frames}-frame future Target"
            )
        split = _string(record["split"], label="candidate.split")
        if split != episode.split:
            raise ValueError("candidate split disagrees with its episode-level split")
        return cls(
            index=index,
            sample_id=sample_id,
            episode_id=episode_id,
            boundary_frame=boundary,
            split=split,
            selection_stratum=_string(
                record["selection_stratum"], label="candidate.selection_stratum"
            ),
            instruction_source=InstructionSource.from_record(
                record["instruction_source"], label="candidate.instruction_source"
            ),
        )

    @property
    def input_range(self) -> tuple[int, int]:
        return (
            self.boundary_frame - DEFAULT_CONFIG.input_frames + 1,
            self.boundary_frame + 1,
        )

    @property
    def target_range(self) -> tuple[int, int]:
        return (
            self.boundary_frame + 1,
            self.boundary_frame + DEFAULT_CONFIG.target_frames + 1,
        )

    @property
    def action_range(self) -> tuple[int, int]:
        return (
            self.boundary_frame,
            self.boundary_frame + DEFAULT_CONFIG.action_frames,
        )

    def safe_record(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "sample_id": self.sample_id,
            "episode_id": self.episode_id,
            "boundary_frame": self.boundary_frame,
            "split": self.split,
            "selection_stratum": self.selection_stratum,
            "instruction_source": self.instruction_source.safe_record(),
        }

    @property
    def record_sha256(self) -> str:
        return canonical_sha256(self.safe_record())


@dataclass(frozen=True)
class CandidateInventory:
    scope: str
    formal_ready: bool
    formal_blockers: tuple[str, ...]
    source_manifest_sha256: str
    candidates: tuple[Candidate, ...]
    candidate_inventory_sha256: str

    @classmethod
    def from_record(
        cls,
        value: Any,
        *,
        source_manifest: SourceManifest,
        require_formal: bool = False,
        config: PipelineConfig = DEFAULT_CONFIG,
    ) -> "CandidateInventory":
        record = _object(
            value,
            (
                "schema_version",
                "task",
                "scope",
                "source_manifest_sha256",
                "formal_ready",
                "formal_blockers",
                "candidate_count",
                "candidates",
                "candidate_inventory_sha256",
            ),
            label="candidate inventory",
        )
        if record["schema_version"] != CANDIDATE_INVENTORY_SCHEMA:
            raise ValueError("unsupported Task 293 candidate inventory schema")
        task = _object(
            record["task"],
            ("id", "name", "modality"),
            label="candidate inventory.task",
        )
        if task != {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        }:
            raise ValueError("candidate inventory task identity mismatch")
        source_digest = _digest(
            record["source_manifest_sha256"],
            label="candidate inventory source_manifest_sha256",
        )
        if source_digest != source_manifest.source_manifest_sha256:
            raise ValueError("candidate inventory is not bound to this source manifest")
        ready = record["formal_ready"]
        if not isinstance(ready, bool):
            raise ValueError("candidate inventory formal_ready must be boolean")
        blockers_raw = record["formal_blockers"]
        if not isinstance(blockers_raw, list):
            raise ValueError("candidate inventory formal_blockers must be a list")
        blockers = tuple(
            _string(item, label=f"candidate inventory.formal_blockers[{index}]")
            for index, item in enumerate(blockers_raw)
        )
        if len(set(blockers)) != len(blockers):
            raise ValueError("candidate inventory blockers contain duplicates")
        if ready != (source_manifest.formal_ready and not blockers):
            raise ValueError("candidate inventory formal readiness is inconsistent")
        candidates_raw = record["candidates"]
        if not isinstance(candidates_raw, list) or not candidates_raw:
            raise ValueError("candidate inventory must contain explicit candidates")
        count = _integer(
            record["candidate_count"],
            label="candidate inventory.candidate_count",
            minimum=1,
        )
        if count != len(candidates_raw):
            raise ValueError("candidate inventory candidate_count mismatch")
        candidates = tuple(
            Candidate.from_record(
                item, episode_map=source_manifest.episode_map, config=config
            )
            for item in candidates_raw
        )
        if tuple(item.index for item in candidates) != tuple(range(len(candidates))):
            raise ValueError(
                "candidate inventory ordinals must be explicit and consecutive"
            )
        identities = {(item.episode_id, item.boundary_frame) for item in candidates}
        if len(identities) != len(candidates):
            raise ValueError(
                "candidate inventory contains duplicate episode/boundary pairs"
            )
        action_end_semantics = {
            item.instruction_source.end_semantics
            for item in candidates
            if item.instruction_source.kind == "action_config"
        }
        if len(action_end_semantics) > 1:
            raise ValueError("candidate inventory mixes action_config end semantics")
        observed_digest = _digest(
            record["candidate_inventory_sha256"], label="candidate inventory digest"
        )
        unsigned = dict(record)
        unsigned.pop("candidate_inventory_sha256")
        if canonical_sha256(unsigned) != observed_digest:
            raise ValueError("candidate inventory digest mismatch")
        if require_formal and not ready:
            raise ValueError("candidate inventory is not formal-ready")
        if (
            require_formal
            and observed_digest not in ALLOWED_FORMAL_CANDIDATE_INVENTORY_SHA256S
        ):
            raise ValueError(
                "formal candidate use is hard-disabled until a reviewed complete "
                "inventory digest is pinned in code"
            )
        return cls(
            scope=_string(record["scope"], label="candidate inventory.scope"),
            formal_ready=ready,
            formal_blockers=blockers,
            source_manifest_sha256=source_digest,
            candidates=candidates,
            candidate_inventory_sha256=observed_digest,
        )


def load_source_manifest(
    path: str | Path,
    *,
    require_formal: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> SourceManifest:
    return SourceManifest.from_record(
        _load_regular_json(path, label="source manifest"),
        require_formal=require_formal,
        config=config,
    )


def load_candidate_inventory(
    path: str | Path,
    *,
    source_manifest: SourceManifest,
    require_formal: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> CandidateInventory:
    return CandidateInventory.from_record(
        _load_regular_json(path, label="candidate inventory"),
        source_manifest=source_manifest,
        require_formal=require_formal,
        config=config,
    )


def select_candidates(
    inventory: CandidateInventory,
    *,
    num_samples: int | None = None,
    indexes: list[int] | tuple[int, ...] = (),
) -> tuple[Candidate, ...]:
    if num_samples is not None and indexes:
        raise ValueError("num_samples and explicit indexes are mutually exclusive")
    if num_samples is not None:
        if (
            isinstance(num_samples, bool)
            or not isinstance(num_samples, int)
            or num_samples < 0
        ):
            raise ValueError("num_samples must be a non-negative integer")
        if num_samples > len(inventory.candidates):
            raise ValueError("num_samples exceeds the frozen candidate inventory")
        return inventory.candidates[:num_samples]
    if indexes:
        if any(
            isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            or index >= len(inventory.candidates)
            for index in indexes
        ):
            raise ValueError("explicit candidate index is outside the inventory")
        if len(set(indexes)) != len(indexes):
            raise ValueError("explicit candidate indexes contain duplicates")
        return tuple(inventory.candidates[index] for index in indexes)
    return inventory.candidates
