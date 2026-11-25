"""Immutable OakInk2 inventory and adjacent 81-to-81 continuation windows."""

from __future__ import annotations

import ast
import hashlib
import json
import pickle
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .prompting import (
    PromptSpec,
    program_prompt_supported,
    prompt_spec_from_mapping,
    validate_prompt_spec,
)


@dataclass(frozen=True)
class SourceObject:
    key: str
    version_id: str
    bytes: int
    sha256: str

    @property
    def uri(self) -> str:
        return f"s3://__OMNI_TV2V_BUCKET__/{self.key}"


@dataclass(frozen=True)
class PreferredProgramSelection:
    primitive: str
    interaction_mode: str
    frame_range: tuple[int, int]
    object_ids: tuple[str, ...]
    object_names: tuple[str, ...]
    camera_serial: str
    window_start_frame_id: int | None
    prompt_spec: PromptSpec


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sequence: str
    annotation: SourceObject
    data: SourceObject
    risk_stratum: str
    preferred_program: PreferredProgramSelection | None


@dataclass(frozen=True)
class ProgramWindow:
    primitive: str
    interaction_mode: str
    frame_range: tuple[int, int]
    input_frame_ids: tuple[int, ...]
    target_frame_ids: tuple[int, ...]
    interacting_object_ids: tuple[str, ...]
    official_description: str
    selection_reason: str
    input_object_motion: float
    target_object_motion: float

    @property
    def frame_ids(self) -> tuple[int, ...]:
        return self.input_frame_ids + self.target_frame_ids


UPSTREAM_MANIFEST = SourceObject(
    config.UPSTREAM_MANIFEST_KEY,
    config.UPSTREAM_MANIFEST_VERSION_ID,
    config.UPSTREAM_MANIFEST_BYTES,
    config.UPSTREAM_MANIFEST_SHA256,
)
PROGRAM = SourceObject(
    config.PROGRAM_KEY,
    config.PROGRAM_VERSION_ID,
    config.PROGRAM_BYTES,
    config.PROGRAM_SHA256,
)
OBJECT_REPAIR = SourceObject(
    config.OBJECT_REPAIR_KEY,
    config.OBJECT_REPAIR_VERSION_ID,
    config.OBJECT_REPAIR_BYTES,
    config.OBJECT_REPAIR_SHA256,
)


class CandidateExclusion(ValueError):
    """A stable source fact excludes one candidate without hiding code drift."""

    def __init__(self, reason_code: str):
        super().__init__(reason_code)
        self.reason_code = reason_code


@dataclass(frozen=True)
class _LazyTorchStorage:
    payload: bytes


class _LazyTorchTensor:
    """Delay deserializing unused OakInk tensors until NumPy requests one."""

    def __init__(self, rebuild_name: str, storage: object, args: tuple[object, ...]):
        self.rebuild_name = rebuild_name
        self.storage = storage
        self.args = args
        self._materialized = None

    def _tensor(self):
        if self._materialized is None:
            if not isinstance(self.storage, _LazyTorchStorage):
                raise ValueError("lazy OakInk tensor has an invalid storage payload")
            import torch

            storage = torch.storage._load_from_bytes(self.storage.payload)
            rebuild = getattr(torch._utils, self.rebuild_name)
            self._materialized = rebuild(storage, *self.args)
        return self._materialized

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        result = self._tensor().detach().cpu().numpy()
        if dtype is not None:
            result = result.astype(dtype, copy=False)
        if copy:
            result = result.copy()
        return result


def _lazy_storage(payload: bytes) -> _LazyTorchStorage:
    return _LazyTorchStorage(payload)


def _lazy_rebuild_tensor(storage, storage_offset, size, stride):
    return _LazyTorchTensor(
        "_rebuild_tensor",
        storage,
        (storage_offset, size, stride),
    )


def _lazy_rebuild_tensor_v2(
    storage,
    storage_offset,
    size,
    stride,
    requires_grad,
    backward_hooks,
    metadata=None,
):
    return _LazyTorchTensor(
        "_rebuild_tensor_v2",
        storage,
        (
            storage_offset,
            size,
            stride,
            requires_grad,
            backward_hooks,
            metadata,
        ),
    )


class _AnnotationUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        lazy = {
            ("torch.storage", "_load_from_bytes"): _lazy_storage,
            ("torch._utils", "_rebuild_tensor"): _lazy_rebuild_tensor,
            ("torch._utils", "_rebuild_tensor_v2"): _lazy_rebuild_tensor_v2,
        }
        if (module, name) in lazy:
            return lazy[(module, name)]
        return super().find_class(module, name)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_cached(path: Path, source: SourceObject) -> None:
    if not path.is_file() or path.stat().st_size != source.bytes:
        raise ValueError(f"cached source size drift: {source.uri}")
    if file_sha256(path) != source.sha256:
        raise ValueError(f"cached source SHA-256 drift: {source.uri}")


def _source_object(value: object, *, expected_key: str) -> SourceObject:
    if not isinstance(value, dict) or set(value) != {
        "key", "version_id", "bytes", "sha256"
    }:
        raise ValueError("source inventory object has invalid fields")
    if value["key"] != expected_key:
        raise ValueError("source inventory key does not match its sequence")
    if (
        not isinstance(value["version_id"], str)
        or not value["version_id"]
        or not isinstance(value["bytes"], int)
        or value["bytes"] <= 0
        or not isinstance(value["sha256"], str)
        or len(value["sha256"]) != 64
    ):
        raise ValueError("source inventory identity is invalid")
    return SourceObject(**value)


def _preferred_selection(value: dict) -> PreferredProgramSelection:
    object_ids = tuple(value["object_ids"])
    object_names = tuple(value["object_names"])
    if (
        not object_ids
        or len(object_ids) != len(object_names)
        or len(object_ids) != len(set(object_ids))
        or any(not isinstance(item, str) or not item for item in (*object_ids, *object_names))
    ):
        raise ValueError("Gate B action-object identity is invalid")
    prompt_spec = prompt_spec_from_mapping(value["prompt_spec"])
    validate_prompt_spec(prompt_spec, expected_object_names=object_names)
    return PreferredProgramSelection(
        primitive=value["primitive"],
        interaction_mode=value["interaction_mode"],
        frame_range=tuple(value["mocap_frame_range"]),
        object_ids=object_ids,
        object_names=object_names,
        camera_serial=value["camera_serial"],
        window_start_frame_id=value["window_start_frame_id"],
        prompt_spec=prompt_spec,
    )


def load_source_inventory(
    path: Path = config.SOURCE_INVENTORY_FILE,
) -> tuple[Candidate, ...]:
    """Load immutable identities, then apply the current task-specific order."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != {
        "schema", "source_dataset", "source_revision", "upstream_manifest",
        "candidate_count", "candidates",
    }:
        raise ValueError("Task 275 source inventory has invalid top-level fields")
    if (
        payload["schema"] != "task275-source-inventory/v3"
        or payload["source_dataset"] != config.SOURCE_DATASET
        or payload["source_revision"] != config.SOURCE_REVISION
        or payload["upstream_manifest"]
        != {
            "key": UPSTREAM_MANIFEST.key,
            "version_id": UPSTREAM_MANIFEST.version_id,
            "bytes": UPSTREAM_MANIFEST.bytes,
            "sha256": UPSTREAM_MANIFEST.sha256,
        }
    ):
        raise ValueError("Task 275 source inventory provenance drift")
    values = payload["candidates"]
    if not isinstance(values, list) or payload["candidate_count"] != len(values):
        raise ValueError("Task 275 source inventory candidate count drift")

    identities: dict[str, tuple[SourceObject, SourceObject]] = {}
    for stored_ordinal, value in enumerate(values, 1):
        if not isinstance(value, dict) or set(value) != {
            "ordinal", "sequence", "annotation", "data",
        }:
            raise ValueError("Task 275 candidate inventory fields drift")
        sequence = value["sequence"]
        if value["ordinal"] != stored_ordinal or not isinstance(sequence, str) or not sequence:
            raise ValueError("Task 275 stored source order is invalid")
        annotation = _source_object(
            value["annotation"],
            expected_key=(
                config.RAW_PREFIX.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
                + f"payloads/anno_preview/{sequence}.pkl"
            ),
        )
        data = _source_object(
            value["data"],
            expected_key=(
                config.RAW_PREFIX.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
                + f"payloads/data/{sequence}.tar"
            ),
        )
        if sequence in identities:
            raise ValueError("Task 275 inventory contains a duplicate sequence")
        identities[sequence] = (annotation, data)

    gate_values = {item["sequence"]: item for item in config.GATE_B_SELECTIONS}
    if len(gate_values) != len(config.GATE_B_SELECTIONS):
        raise ValueError("Task 275 Gate B sequences must be distinct")
    if not set(gate_values).issubset(identities):
        raise ValueError("Task 275 Gate B sequence is absent from frozen Raw inventory")
    ordered_sequences = list(gate_values) + sorted(set(identities) - set(gate_values))
    candidates = []
    for ordinal, sequence in enumerate(ordered_sequences, 1):
        annotation, data = identities[sequence]
        gate = gate_values.get(sequence)
        candidates.append(
            Candidate(
                ordinal=ordinal,
                sequence=sequence,
                annotation=annotation,
                data=data,
                risk_stratum=gate["stratum"] if gate else "source-sequence-lexical",
                preferred_program=_preferred_selection(gate) if gate else None,
            )
        )
    if len(candidates) != 627:
        raise ValueError("Task 275 inventory must contain 627 unique source sequences")
    return tuple(candidates)


def load_annotation(path: Path) -> dict:
    with path.open("rb") as handle:
        record = _AnnotationUnpickler(handle).load()
    required = {"cam_def", "frame_id_list", "obj_list", "obj_transf"}
    if not isinstance(record, dict) or not required.issubset(record):
        raise ValueError("OakInk annotation does not have the required continuation fields")
    frame_ids = record["frame_id_list"]
    if (
        not isinstance(frame_ids, list)
        or not frame_ids
        or any(not isinstance(item, int) for item in frame_ids)
        or frame_ids != sorted(frame_ids)
        or len(frame_ids) != len(set(frame_ids))
    ):
        raise ValueError("OakInk frame IDs must be distinct and strictly increasing")
    object_ids = record["obj_list"]
    if (
        not isinstance(object_ids, list)
        or not object_ids
        or any(not isinstance(item, str) or not item for item in object_ids)
        or len(object_ids) != len(set(object_ids))
    ):
        raise ValueError("OakInk obj_list must contain distinct non-empty IDs")
    if not isinstance(record["obj_transf"], dict):
        raise ValueError("OakInk obj_transf must be an object mapping")
    cam_def = record["cam_def"]
    if (
        not isinstance(cam_def, dict)
        or not cam_def
        or any(not isinstance(key, str) or not key for key in cam_def)
    ):
        raise ValueError("OakInk cam_def must contain camera serials")
    return record


def load_object_catalog(path: Path) -> dict[str, str]:
    with tarfile.open(path, "r") as archive:
        try:
            member = archive.getmember("object_repair/obj_desc.json")
        except KeyError as error:
            raise ValueError("object catalogue archive lacks obj_desc.json") from error
        handle = archive.extractfile(member)
        if not member.isfile() or handle is None:
            raise ValueError("object description catalogue is not readable")
        payload = json.load(handle)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("object description catalogue is invalid")
    result = {}
    for object_id, item in payload.items():
        if (
            not isinstance(object_id, str)
            or not isinstance(item, dict)
            or item.get("obj_id") != object_id
            or not isinstance(item.get("obj_name"), str)
            or not item["obj_name"].strip()
        ):
            raise ValueError("object description catalogue entry is invalid")
        result[object_id] = item["obj_name"].strip()
    return result


def object_names_for_window(
    catalogue: dict[str, str], window: ProgramWindow
) -> tuple[str, ...]:
    try:
        return tuple(catalogue[object_id] for object_id in window.interacting_object_ids)
    except KeyError as error:
        raise ValueError("program object lacks an official natural name") from error


def selected_frames(annotation: dict) -> tuple[int, ...]:
    return tuple(annotation["frame_id_list"])


def _official_description(item: dict) -> str:
    desc_info = item.get("desc_info")
    candidates = []
    if isinstance(desc_info, dict):
        candidates.extend(
            desc_info.get(key) for key in ("seg_desc", "task_desc", "description")
        )
    candidates.extend(item.get(key) for key in ("seg_desc", "task_desc", "description"))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return " ".join(candidate.split())
    # The bound program archive predates mandatory descriptions for some rows.
    # A curated Gate B prompt may still be used, but uncurated Full candidates
    # will be excluded by the prompt catalogue rather than guessed.
    return ""


def _program_entries(program_tar: Path, sequence: str) -> list[dict]:
    member_name = f"program/program_info/{sequence}.json"
    with tarfile.open(program_tar, "r") as archive:
        try:
            member = archive.getmember(member_name)
        except KeyError as error:
            raise ValueError("bound OakInk program archive lacks a source sequence") from error
        handle = archive.extractfile(member)
        if not member.isfile() or handle is None:
            raise ValueError("OakInk program_info member is not a readable file")
        program = json.load(handle)
    if not isinstance(program, dict):
        raise ValueError("OakInk program_info must be an object")

    entries = []
    for encoded_range, item in program.items():
        if not isinstance(item, dict):
            raise ValueError("OakInk primitive program entry must be an object")
        try:
            side_ranges = ast.literal_eval(encoded_range)
        except (ValueError, SyntaxError) as error:
            raise ValueError("OakInk primitive frame range is invalid") from error
        if not isinstance(side_ranges, tuple) or len(side_ranges) != 2:
            raise ValueError("OakInk primitive frame range must contain two hands")
        active_ranges = []
        for value in side_ranges:
            if value is None:
                continue
            if (
                not isinstance(value, tuple)
                or len(value) != 2
                or any(not isinstance(bound, int) for bound in value)
                or value[0] >= value[1]
            ):
                raise ValueError("OakInk primitive hand interval is invalid")
            active_ranges.append(value)
        if not active_ranges:
            raise ValueError("OakInk primitive has no active hand interval")
        primitive = item.get("primitive")
        mode = item.get("interaction_mode")
        objects = item.get("obj_list")
        if (
            not isinstance(primitive, str)
            or not primitive
            or mode not in {"rh_main", "lh_main", "bh_main"}
            or not isinstance(objects, list)
            or any(not isinstance(value, str) or not value for value in objects)
        ):
            raise ValueError("OakInk primitive identity fields are invalid")
        if not objects:
            continue
        entries.append(
            {
                "primitive": primitive,
                "interaction_mode": mode,
                "frame_range": (
                    min(value[0] for value in active_ranges),
                    max(value[1] for value in active_ranges),
                ),
                "interacting_object_ids": tuple(objects),
                "official_description": _official_description(item),
            }
        )
    if not entries:
        raise CandidateExclusion("no-object-bearing-program-entry")
    return entries


def _rigid_motion(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if (
        first.shape != (4, 4)
        or second.shape != (4, 4)
        or not np.all(np.isfinite(first))
        or not np.all(np.isfinite(second))
    ):
        raise ValueError("OakInk object transform is not one finite 4x4 pose")
    translation = float(np.linalg.norm(second[:3, 3] - first[:3, 3]))
    relative = first[:3, :3].T @ second[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    rotation = float(np.arccos(cosine))
    return translation + config.ROTATION_MOTION_RADIUS_METERS * rotation


def _object_poses(
    annotation: dict,
    frame_ids: tuple[int, ...],
    object_ids: tuple[str, ...],
) -> dict[str, tuple[np.ndarray, ...]]:
    if not object_ids or len(object_ids) != len(set(object_ids)):
        raise ValueError("continuation window requires distinct official action objects")
    if not set(object_ids).issubset(annotation["obj_list"]):
        raise ValueError("official action object is absent from annotation.obj_list")
    result = {}
    for object_id in object_ids:
        try:
            result[object_id] = tuple(
                np.asarray(annotation["obj_transf"][object_id][frame_id])
                for frame_id in frame_ids
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"missing action-object pose for {object_id}") from error
    return result


def _motion_scores(
    poses: dict[str, tuple[np.ndarray, ...]], offset: int
) -> tuple[float, float, float]:
    adjacent = _adjacent_motion(poses)
    side = config.FRAMES_PER_SIDE
    input_motion = float(np.sum(adjacent[offset:offset + side - 1]))
    boundary_motion = float(adjacent[offset + side - 1])
    target_motion = float(
        np.sum(adjacent[offset + side:offset + 2 * side - 1])
    )
    return input_motion, boundary_motion, target_motion


def _adjacent_motion(
    poses: dict[str, tuple[np.ndarray, ...]],
) -> np.ndarray:
    frame_count = len(next(iter(poses.values())))
    if frame_count < 2 or any(len(values) != frame_count for values in poses.values()):
        raise ValueError("action-object pose timelines do not share one valid length")
    result = np.zeros(frame_count - 1, dtype=np.float64)
    for values in poses.values():
        result += np.fromiter(
            (
                _rigid_motion(values[index], values[index + 1])
                for index in range(frame_count - 1)
            ),
            dtype=np.float64,
            count=frame_count - 1,
        )
    return result


def _continuation_window_offset(
    annotation: dict,
    active: tuple[int, ...],
    object_ids: tuple[str, ...],
) -> tuple[int, float, float]:
    if len(active) < config.TOTAL_WINDOW_FRAMES:
        raise ValueError("primitive is shorter than 81 Input plus 81 Target frames")
    poses = _object_poses(annotation, active, object_ids)
    adjacent = _adjacent_motion(poses)
    prefix = np.concatenate(([0.0], np.cumsum(adjacent)))
    active_center = (len(active) - 1) / 2.0
    best: tuple[tuple[float, ...], int, float, float] | None = None
    for offset in range(len(active) - config.TOTAL_WINDOW_FRAMES + 1):
        side = config.FRAMES_PER_SIDE
        input_motion = float(prefix[offset + side - 1] - prefix[offset])
        boundary_motion = float(adjacent[offset + side - 1])
        target_motion = float(
            prefix[offset + 2 * side - 1] - prefix[offset + side]
        )
        center = offset + (config.TOTAL_WINDOW_FRAMES - 1) / 2.0
        key = (
            round(target_motion, 12),
            round(min(input_motion, target_motion), 12),
            round(input_motion + boundary_motion + target_motion, 12),
            -abs(center - active_center),
            -offset,
        )
        item = (key, offset, input_motion, target_motion)
        if best is None or item[0] > best[0]:
            best = item
    if best is None:
        raise ValueError("no valid 162-frame continuation window was found")
    return best[1], best[2], best[3]


def load_program_window(
    program_tar: Path,
    sequence: str,
    annotation: dict,
    preferred: PreferredProgramSelection | None = None,
) -> ProgramWindow:
    """Choose 162 adjacent source positions and split them 81 then 81."""
    frame_ids = selected_frames(annotation)
    if len(frame_ids) < config.TOTAL_WINDOW_FRAMES:
        raise CandidateExclusion("source-shorter-than-162-frames")
    entries = _program_entries(program_tar, sequence)
    if preferred is not None:
        matches = [
            item for item in entries
            if item["primitive"] == preferred.primitive
            and item["interaction_mode"] == preferred.interaction_mode
            and item["frame_range"] == preferred.frame_range
        ]
        if len(matches) != 1:
            raise ValueError("preferred OakInk program selection is not unique")
        selected = matches[0]
        if selected["interacting_object_ids"] != preferred.object_ids:
            raise ValueError("preferred Gate B action-object roster drifted")
        reason = "frozen-gate-b-continuation-selection"
    else:
        eligible = []
        for item in entries:
            start, stop = item["frame_range"]
            aligned = sum(start <= frame_id < stop for frame_id in frame_ids)
            if (
                item["primitive"] != "hold"
                and program_prompt_supported(item["primitive"])
                and aligned >= config.TOTAL_WINDOW_FRAMES
            ):
                eligible.append((item, aligned))
        if not eligible:
            raise CandidateExclusion("no-162-frame-promptable-non-hold-action")
        selected, _ = min(
            eligible,
            key=lambda pair: (
                -pair[1],
                -len(pair[0]["interacting_object_ids"]),
                pair[0]["primitive"],
                pair[0]["interaction_mode"],
                pair[0]["frame_range"],
            ),
        )
        reason = "longest-aligned-non-hold-continuation"

    start, stop = selected["frame_range"]
    active = tuple(frame_id for frame_id in frame_ids if start <= frame_id < stop)
    if len(active) < config.TOTAL_WINDOW_FRAMES:
        raise CandidateExclusion("selected-action-shorter-than-162-frames")
    object_ids = selected["interacting_object_ids"]
    if not set(object_ids).issubset(annotation["obj_list"]):
        if preferred is not None:
            raise ValueError(
                "preferred official action object is absent from annotation.obj_list"
            )
        raise CandidateExclusion(
            "official-action-object-absent-from-annotation"
        )
    if preferred is not None and preferred.window_start_frame_id is not None:
        try:
            offset = active.index(preferred.window_start_frame_id)
        except ValueError as error:
            raise ValueError("frozen continuation start is absent from active RGB frames") from error
        if offset + config.TOTAL_WINDOW_FRAMES > len(active):
            raise ValueError("frozen continuation window exceeds the selected primitive")
        poses = _object_poses(annotation, active, object_ids)
        input_motion, _, target_motion = _motion_scores(poses, offset)
    else:
        offset, input_motion, target_motion = _continuation_window_offset(
            annotation, active, object_ids
        )
    if target_motion <= config.MIN_TARGET_OBJECT_MOTION:
        raise CandidateExclusion("target-action-object-static")
    combined = active[offset:offset + config.TOTAL_WINDOW_FRAMES]
    input_ids = combined[:config.FRAMES_PER_SIDE]
    target_ids = combined[config.FRAMES_PER_SIDE:]
    positions = [frame_ids.index(frame_id) for frame_id in combined]
    if positions != list(range(positions[0], positions[0] + config.TOTAL_WINDOW_FRAMES)):
        raise ValueError("Input and Target are not adjacent positions in frame_id_list")
    return ProgramWindow(
        primitive=selected["primitive"],
        interaction_mode=selected["interaction_mode"],
        frame_range=selected["frame_range"],
        input_frame_ids=input_ids,
        target_frame_ids=target_ids,
        interacting_object_ids=object_ids,
        official_description=selected["official_description"],
        selection_reason=reason,
        input_object_motion=input_motion,
        target_object_motion=target_motion,
    )


def frame_positions(annotation: dict, window: ProgramWindow) -> tuple[int, ...]:
    index = {frame_id: position for position, frame_id in enumerate(selected_frames(annotation))}
    try:
        positions = tuple(index[frame_id] for frame_id in window.frame_ids)
    except KeyError as error:
        raise ValueError("continuation frame is absent from source frame_id_list") from error
    if positions != tuple(range(positions[0], positions[0] + config.TOTAL_WINDOW_FRAMES)):
        raise ValueError("continuation positions are not strictly adjacent")
    return positions


def camera_serial(annotation: dict, requested: str | None = None) -> str:
    serial = requested or config.DEFAULT_CAMERA_SERIAL
    if serial not in annotation["cam_def"]:
        raise ValueError(f"OakInk annotation does not define camera serial {serial}")
    return serial


def extract_frames(
    data_tar: Path,
    destination: Path,
    sequence: str,
    serial: str,
    frame_ids: tuple[int, ...],
) -> list[Path]:
    """Extract exact source PNGs, refusing duplicates, gaps, or padding."""
    if len(frame_ids) != config.TOTAL_WINDOW_FRAMES or len(set(frame_ids)) != len(frame_ids):
        raise ValueError("Task 275 extraction requires 162 distinct frame IDs")
    wanted = {
        f"{sequence}/{serial}/{frame_id:06d}.png": frame_id
        for frame_id in frame_ids
    }
    destination.mkdir(parents=True, exist_ok=True)
    found: dict[int, Path] = {}
    with tarfile.open(data_tar, "r") as archive:
        for member in archive:
            key = member.name.lstrip("./")
            if key not in wanted:
                continue
            if not member.isfile() or wanted[key] in found:
                raise ValueError(f"invalid duplicate Raw frame member: {key}")
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"cannot extract Raw frame member: {key}")
            output = destination / f"{wanted[key]:06d}.png"
            with output.open("xb") as handle:
                while chunk := source.read(1024 * 1024):
                    handle.write(chunk)
            found[wanted[key]] = output
    if set(found) != set(frame_ids):
        raise ValueError("not every continuation frame exists in the immutable source tar")
    return [found[frame_id] for frame_id in frame_ids]
