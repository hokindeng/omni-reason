"""Native AgiBot Beta source resolution, HDF5 audit, and conditioning load."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .config import DEFAULT_CONFIG, PipelineConfig
from .manifests import (
    Candidate,
    EpisodeSpec,
    FileIdentity,
    SourceManifest,
    canonical_sha256,
    loads_unique_json,
)


TASK_CATALOG_EXPORT_SCHEMA = "task293-task-catalog-export/1"


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _pointer(value: Any, pointer: str, *, label: str) -> Any:
    current = value
    for raw_token in pointer.split("/")[1:]:
        token = raw_token.replace("~1", "/").replace("~0", "~")
        try:
            if isinstance(current, list):
                if not token.isdigit() or (len(token) > 1 and token.startswith("0")):
                    raise KeyError(token)
                current = current[int(token)]
            elif isinstance(current, dict):
                current = current[token]
            else:
                raise KeyError(token)
        except (IndexError, KeyError) as error:
            raise ValueError(
                f"{label} JSON pointer does not resolve: {pointer}"
            ) from error
    return current


def _json_number(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer frame index")
    return value


@dataclass(frozen=True)
class ConditioningRecord:
    instruction: str
    instruction_provenance: dict[str, Any]
    state_t: tuple[float, ...]
    future_actions: tuple[tuple[float, ...], ...]
    input_timestamps_ns: tuple[int | float, ...]
    target_timestamps_ns: tuple[int | float, ...]
    action_timestamps_ns: tuple[int | float, ...]
    unconditioned_max_deltas: dict[str, float]
    source_files: dict[str, dict[str, Any]]


class SourceResolver:
    """Resolve only files named and hash-bound by the native source manifest."""

    def __init__(
        self,
        raw_root: str | Path,
        manifest: SourceManifest,
        *,
        config: PipelineConfig = DEFAULT_CONFIG,
    ):
        requested_root = Path(raw_root)
        if requested_root.is_symlink():
            raise ValueError("Raw root must not be a symlink")
        self.raw_root = requested_root.resolve()
        if not self.raw_root.is_dir() or self.raw_root.is_symlink():
            raise ValueError("Raw root must be a real directory")
        self.manifest = manifest
        self.config = config
        self._verified: dict[
            tuple[str, int, str, str, str, str],
            tuple[Path, tuple[int, int, int, int, int]],
        ] = {}
        self._catalog_records: dict[str, dict[str, Any]] | None = None

    def resolve_file(self, identity: FileIdentity, *, label: str) -> Path:
        key = (
            identity.relative_path,
            identity.size_bytes,
            identity.sha256,
            identity.container_uri,
            identity.container_sha256,
            identity.member_name,
        )
        cached = self._verified.get(key)
        if cached is not None:
            cached_path, cached_signature = cached
            if cached_path.is_symlink() or not cached_path.is_file():
                raise ValueError(f"{label} changed after source identity verification")
            current = cached_path.stat()
            current_signature = (
                current.st_dev,
                current.st_ino,
                current.st_size,
                current.st_mtime_ns,
                current.st_ctime_ns,
            )
            if current_signature != cached_signature:
                raise ValueError(f"{label} changed after source identity verification")
            return cached_path
        unresolved = self.raw_root / identity.relative_path
        if unresolved.is_symlink():
            raise ValueError(f"{label} must not be a symlink")
        path = unresolved.resolve()
        try:
            path.relative_to(self.raw_root)
        except ValueError as error:
            raise ValueError(f"{label} escapes the Raw root") from error
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"{label} bytes do not match the frozen source identity")
        before = path.stat()
        before_signature = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        observed_sha256 = sha256_file(path)
        after = path.stat()
        after_signature = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if (
            before_signature != after_signature
            or after.st_size != identity.size_bytes
            or observed_sha256 != identity.sha256
        ):
            raise ValueError(f"{label} bytes do not match the frozen source identity")
        self._verified[key] = (path, after_signature)
        return path

    def audit_task_catalog(self) -> dict[str, dict[str, Any]]:
        if self._catalog_records is not None:
            self.resolve_file(
                self.manifest.task_catalog_upstream_file,
                label="Task Catalog upstream workbook",
            )
            self.resolve_file(
                self.manifest.task_catalog_export_file,
                label="Task Catalog canonical export",
            )
            return self._catalog_records
        upstream = self.resolve_file(
            self.manifest.task_catalog_upstream_file,
            label="Task Catalog upstream workbook",
        )
        export = self.resolve_file(
            self.manifest.task_catalog_export_file,
            label="Task Catalog canonical export",
        )
        try:
            payload = loads_unique_json(
                export.read_text(encoding="utf-8"), label="Task Catalog export"
            )
        except UnicodeDecodeError as error:
            raise ValueError("Task Catalog export is not valid UTF-8 JSON") from error
        expected_keys = (
            "schema_version",
            "upstream_relative_path",
            "upstream_sha256",
            "record_count",
            "records",
            "task_catalog_export_sha256",
        )
        if not isinstance(payload, dict) or tuple(payload) != expected_keys:
            raise ValueError(
                "Task Catalog export root fields/key order are not canonical"
            )
        if (
            payload["schema_version"] != TASK_CATALOG_EXPORT_SCHEMA
            or payload["upstream_relative_path"]
            != self.manifest.task_catalog_upstream_file.relative_path
            or payload["upstream_sha256"] != sha256_file(upstream)
        ):
            raise ValueError("Task Catalog export is not bound to the frozen workbook")
        unsigned = dict(payload)
        observed_digest = unsigned.pop("task_catalog_export_sha256")
        if canonical_sha256(unsigned) != observed_digest:
            raise ValueError("Task Catalog export digest mismatch")
        raw_records = payload["records"]
        if (
            isinstance(payload["record_count"], bool)
            or not isinstance(payload["record_count"], int)
            or not isinstance(raw_records, list)
            or payload["record_count"] != len(raw_records)
            or not raw_records
        ):
            raise ValueError("Task Catalog export count is invalid")
        records: dict[str, dict[str, Any]] = {}
        for index, record in enumerate(raw_records):
            if not isinstance(record, dict) or tuple(record) != (
                "task_id",
                "end_effector",
                "source_row_sha256",
            ):
                raise ValueError(f"Task Catalog record {index} is not canonical")
            task_id = record["task_id"]
            if not isinstance(task_id, str) or not task_id or task_id in records:
                raise ValueError("Task Catalog export has an invalid/duplicate task_id")
            if record["end_effector"] not in {"grippers", "dexhand"}:
                raise ValueError("Task Catalog export has an unsupported end_effector")
            digest = record["source_row_sha256"]
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise ValueError("Task Catalog source-row digest is invalid")
            records[task_id] = record
        self.resolve_file(
            self.manifest.task_catalog_upstream_file,
            label="Task Catalog upstream workbook",
        )
        self.resolve_file(
            self.manifest.task_catalog_export_file,
            label="Task Catalog canonical export",
        )
        self._catalog_records = records
        return records

    def _audit_catalog_episode(self, episode: EpisodeSpec) -> None:
        record = self.audit_task_catalog().get(episode.task_id)
        if record is None:
            raise ValueError(
                "episode task_id is absent from the official Task Catalog export"
            )
        if (
            record["end_effector"] != episode.catalog_end_effector
            or canonical_sha256(record) != episode.task_catalog_record_sha256
        ):
            raise ValueError(
                "episode Task Catalog provenance does not match the frozen record"
            )

    def _load_task_info_record(self, episode: EpisodeSpec) -> dict[str, Any]:
        source = self.resolve_file(
            episode.task_info_file, label="episode task-info JSON"
        )
        try:
            payload = loads_unique_json(
                source.read_text(encoding="utf-8"), label="episode task-info file"
            )
        except UnicodeDecodeError as error:
            raise ValueError(
                "episode task-info file is not valid UTF-8 JSON"
            ) from error
        record = _pointer(
            payload,
            episode.task_info_record_pointer,
            label="task-info record",
        )
        if not isinstance(record, dict):
            raise ValueError("task-info record pointer must resolve to an object")
        if canonical_sha256(record) != episode.task_info_record_sha256:
            raise ValueError("task-info record digest mismatch")
        if str(record.get("episode_id")) != episode.episode_id:
            raise ValueError("task-info episode_id mismatch")
        if "task_id" in record:
            if str(record["task_id"]) != episode.task_id:
                raise ValueError("task-info task_id mismatch")
        else:
            expected_member = f"task_info/task_{episode.task_id}.json"
            if episode.task_info_file.member_name != expected_member:
                raise ValueError(
                    "task-info record without task_id is not bound to the "
                    "canonical task-scoped member"
                )
        self.resolve_file(episode.task_info_file, label="episode task-info JSON")
        return record

    def _instruction(
        self,
        record: dict[str, Any],
        candidate: Candidate,
    ) -> tuple[str, dict[str, Any]]:
        specification = candidate.instruction_source
        text = _pointer(record, specification.text_pointer, label="instruction text")
        if not isinstance(text, str) or not text or text != text.strip():
            raise ValueError("source instruction is empty or not trimmed")
        provenance: dict[str, Any] = {
            "kind": specification.kind,
            "text_pointer": specification.text_pointer,
            "start_pointer": specification.start_pointer,
            "end_pointer": specification.end_pointer,
            "end_semantics": specification.end_semantics,
            "start_frame": None,
            "end_frame": None,
        }
        if specification.kind == "action_config":
            assert specification.start_pointer is not None
            assert specification.end_pointer is not None
            start = _json_number(
                _pointer(
                    record, specification.start_pointer, label="instruction start"
                ),
                label="instruction start",
            )
            end = _json_number(
                _pointer(record, specification.end_pointer, label="instruction end"),
                label="instruction end",
            )
            action_start, action_end = candidate.action_range
            covers_action_horizon = (
                start <= action_start and action_end - 1 <= end
                if specification.end_semantics == "inclusive"
                else start <= action_start and action_end <= end
            )
            if start < 0 or end < start or not covers_action_horizon:
                raise ValueError(
                    "action_config instruction does not cover the complete "
                    "future action horizon"
                )
            provenance["start_frame"] = start
            provenance["end_frame"] = end
        return text, provenance

    @staticmethod
    def _dataset(
        handle: h5py.File,
        path: str,
        *,
        dtype: str,
        shape: tuple[int, ...] | None,
        label: str,
    ) -> np.ndarray:
        prefix = ""
        for component in path.strip("/").split("/"):
            prefix += f"/{component}"
            link = handle.get(prefix, getlink=True)
            if not isinstance(link, h5py.HardLink):
                raise ValueError(
                    f"{label} must not traverse external or soft HDF5 links"
                )
        if path not in handle or not isinstance(handle[path], h5py.Dataset):
            raise ValueError(f"{label} HDF5 dataset is missing")
        dataset = handle[path]
        if dataset.is_virtual or dataset.external:
            raise ValueError(f"{label} must not use virtual/external HDF5 storage")
        if str(dataset.dtype) != dtype:
            raise ValueError(
                f"{label} dtype {dataset.dtype} differs from frozen {dtype}"
            )
        if shape is not None and tuple(dataset.shape) != shape:
            raise ValueError(
                f"{label} shape {tuple(dataset.shape)} differs from frozen {shape}"
            )
        value = np.asarray(dataset[...])
        if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            raise ValueError(f"{label} contains non-numeric or non-finite values")
        return value

    def conditioning(
        self,
        candidate: Candidate,
    ) -> ConditioningRecord:
        episode = self.manifest.episode_map.get(candidate.episode_id)
        if episode is None:
            raise ValueError("candidate episode is not in the source manifest")
        self._audit_catalog_episode(episode)
        task_info = self._load_task_info_record(episode)
        instruction, instruction_provenance = self._instruction(task_info, candidate)
        proprio_path = self.resolve_file(
            episode.proprio.file, label="episode proprio HDF5"
        )
        specification = episode.proprio
        with h5py.File(proprio_path, "r") as handle:
            timestamps = self._dataset(
                handle,
                specification.timestamp_dataset,
                dtype=specification.timestamp_dtype,
                shape=(episode.frame_count,),
                label="timestamp",
            )
            state = self._dataset(
                handle,
                specification.state_dataset,
                dtype=specification.state_dtype,
                shape=(episode.frame_count, self.config.state_dim),
                label="14D state",
            )
            action = self._dataset(
                handle,
                specification.action_dataset,
                dtype=specification.action_dtype,
                shape=(episode.frame_count, self.config.action_dim),
                label="14D released joint-position action trajectory",
            )
            if (
                specification.state_dataset == specification.action_dataset
                or h5py.h5o.get_info(handle[specification.state_dataset].id).addr
                == h5py.h5o.get_info(handle[specification.action_dataset].id).addr
            ):
                raise ValueError("state and action resolve to the same HDF5 object")
            action_index = self._dataset(
                handle,
                specification.action_index_dataset,
                dtype=specification.action_index_dtype,
                shape=None,
                label="action index",
            )
            if (
                not np.issubdtype(action_index.dtype, np.integer)
                or action_index.ndim != 1
                or len(action_index) == 0
                or np.any(np.diff(action_index) <= 0)
                or int(action_index[0]) < 0
                or int(action_index[-1]) >= episode.frame_count
            ):
                raise ValueError(
                    "joint-action control-send indices must be a nonempty, strictly "
                    "increasing in-range audit stream"
                )
            if specification.timestamp_unit == "ns" and np.issubdtype(
                timestamps.dtype, np.integer
            ):
                timestamps_ns: tuple[int | float, ...] = tuple(
                    int(value) for value in timestamps
                )
            else:
                timestamp_scale = 1.0 if specification.timestamp_unit == "ns" else 1e9
                timestamps_ns = tuple(
                    float(value) * timestamp_scale for value in timestamps
                )
            deltas = tuple(
                right - left for left, right in zip(timestamps_ns, timestamps_ns[1:])
            )
            ideal_delta = 1_000_000_000.0 / self.config.rate_hz
            median_delta = float(np.median(np.asarray(deltas, dtype=np.float64)))
            if (
                not all(math.isfinite(float(value)) for value in timestamps_ns)
                or any(
                    not math.isfinite(float(delta)) or delta <= 0 for delta in deltas
                )
                or abs(median_delta - ideal_delta) > self.config.timestamp_tolerance_ns
                or max(float(delta) for delta in deltas) > 2.1 * ideal_delta
            ):
                raise ValueError(
                    "HDF5 timestamps are not a monotonic, nominal-30 Hz source-index "
                    "stream (isolated dropped capture intervals may span at most two "
                    "nominal frames)"
                )

            target_start, target_end = candidate.target_range
            control_start = candidate.boundary_frame
            control_end = target_end
            unconditioned_deltas: dict[str, float] = {}
            for item in specification.unconditioned_state_datasets:
                values = self._dataset(
                    handle,
                    item.dataset,
                    dtype=item.dtype,
                    shape=None,
                    label=f"unconditioned {item.name} state",
                )
                if values.ndim < 1 or values.shape[0] != episode.frame_count:
                    raise ValueError(
                        f"unconditioned {item.name} state is not frame-aligned"
                    )
                window = values[control_start:control_end]
                if len(window) != self.config.target_frames + 1:
                    raise ValueError("unconditioned control audit window is incomplete")
                observed = float(np.max(np.abs(window.astype(np.float64) - window[0])))
                if not math.isfinite(observed) or observed > item.max_delta:
                    raise ValueError(
                        f"unconditioned {item.name} changes during the future window"
                    )
                unconditioned_deltas[item.name] = observed

            action_window = action[candidate.action_range[0] : candidate.action_range[1]]
            if len(action_window) != self.config.action_frames:
                raise ValueError("joint-action trajectory audit window is incomplete")
            issued_delta = float(
                np.max(np.abs(action_window.astype(np.float64) - action_window[0]))
            )
            if not math.isfinite(issued_delta) or issued_delta <= 1e-9:
                raise ValueError(
                    "future joint-action trajectory is constant; candidate is not visibly "
                    "action-conditioned"
                )

        self.resolve_file(episode.proprio.file, label="episode proprio HDF5")

        input_start, input_end = candidate.input_range
        action_start, action_end = candidate.action_range

        source_files = {
            "task_info": episode.task_info_file.safe_record(),
            "proprio": episode.proprio.file.safe_record(),
            "cameras": {
                view: camera.file.safe_record() for view, camera in episode.cameras
            },
        }
        return ConditioningRecord(
            instruction=instruction,
            instruction_provenance=instruction_provenance,
            state_t=tuple(float(value) for value in state[candidate.boundary_frame]),
            future_actions=tuple(
                tuple(float(value) for value in row)
                for row in action[action_start:action_end]
            ),
            input_timestamps_ns=timestamps_ns[input_start:input_end],
            target_timestamps_ns=timestamps_ns[target_start:target_end],
            action_timestamps_ns=timestamps_ns[action_start:action_end],
            unconditioned_max_deltas=unconditioned_deltas,
            source_files=source_files,
        )

    def camera_paths(self, episode: EpisodeSpec) -> tuple[Path, Path, Path]:
        return tuple(
            self.resolve_file(camera.file, label=f"{view} camera video")
            for view, camera in episode.cameras
        )  # type: ignore[return-value]

    def verify_episode_files(self, episode: EpisodeSpec) -> None:
        self.resolve_file(
            self.manifest.task_catalog_upstream_file,
            label="Task Catalog upstream workbook",
        )
        self.resolve_file(
            self.manifest.task_catalog_export_file,
            label="Task Catalog canonical export",
        )
        self.resolve_file(episode.task_info_file, label="episode task-info JSON")
        self.resolve_file(episode.proprio.file, label="episode proprio HDF5")
        for view, camera in episode.cameras:
            self.resolve_file(camera.file, label=f"{view} camera video")
