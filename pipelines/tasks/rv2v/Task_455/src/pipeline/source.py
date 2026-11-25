"""HDF5 schema validation and deterministic Task 455 candidate planning."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import hdf5plugin  # noqa: F401  # Registers the Blosc HDF5 filter used by pixels.
import h5py
import numpy as np

from .config import (
    CUBE_POSITION_PATH_CANDIDATES,
    CUBE_QUATERNION_PATH_CANDIDATES,
    CUBE_YAW_PATH_CANDIDATES,
    EPISODE_ID_PATH,
    EPISODE_INDEX_PATH,
    GOAL_POSITION_SETTLING_TOLERANCE_METRES,
    INPUT_HISTORY_FRAMES,
    LARGE_TRANSLATION_METRES,
    LARGE_YAW_RADIANS,
    LONG_TARGET_FRAMES,
    MAX_GOAL_POSITION_SETTLED_LEAD_FRAMES,
    MAX_STABLE_TRANSLATION_METRES,
    MAX_STABLE_YAW_RADIANS,
    MIN_TARGET_FRAMES,
    MIN_TRANSLATION_METRES,
    MIN_YAW_RADIANS,
    PIXELS_PATH_CANDIDATES,
    RAW_ARCHIVE_ETAG,
    RAW_ARCHIVE_BYTES,
    RAW_ARCHIVE_SHA256,
    RAW_MEMBER,
    RAW_MEMBER_BYTES,
    RAW_MEMBER_SHA256,
    RAW_S3_URI,
    RAW_SOURCE_MANIFEST_BYTES,
    RAW_SOURCE_MANIFEST_SHA256,
    RAW_SOURCE_MANIFEST_URI,
    RAW_SOURCE_MANIFEST_VERSION_ID,
    RAW_VERSION_ID,
    STABILITY_FRAMES,
    STEP_INDEX_PATH,
    SUCCESS_PATH,
    TASK_ID,
    TASK_NAME,
    TARGET_BLOCK_PATH,
    TARGET_POSITION_PATH,
    TARGET_YAW_PATH,
)


@dataclass(frozen=True)
class SourceLayout:
    pixels_path: str
    position_path: str
    yaw_path: str | None
    quaternion_path: str | None
    success_path: str
    target_block_path: str
    target_position_path: str
    target_yaw_path: str
    episode_lengths_path: str
    episode_offsets_path: str
    episode_indices_path: str
    step_indices_path: str
    episode_ids_path: str
    total_steps: int
    episode_count: int
    pixel_height: int
    pixel_width: int


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    sample_id: str
    episode_index: int
    episode_id: int
    episode_offset: int
    episode_length: int
    input_start: int
    boundary: int
    target_end: int
    goal_frame: int
    boundary_position: tuple[float, float, float]
    goal_position: tuple[float, float, float]
    boundary_yaw: float
    goal_yaw: float
    translation_metres: float
    yaw_radians: float
    stable_translation_metres: float
    stable_yaw_radians: float
    simulator_target_position: tuple[float, float, float]
    simulator_target_yaw: float
    goal_target_translation_error_metres: float
    goal_target_yaw_error_radians: float
    goal_position_first_settled_frame: int
    goal_position_settled_lead_frames: int
    motion_stratum: str


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_canonical(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def wrapped_angle_delta(left: np.ndarray | float, right: np.ndarray | float):
    return np.abs((np.asarray(left) - np.asarray(right) + np.pi) % (2 * np.pi) - np.pi)


def quaternion_wxyz_to_yaw(values: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("cube quaternion dataset must have shape [steps, 4]")
    w, x, y, z = (values[:, index] for index in range(4))
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _dataset_paths(handle: h5py.File) -> list[str]:
    paths: list[str] = []

    def visitor(name: str, item: Any) -> None:
        if isinstance(item, h5py.Dataset):
            paths.append(name)

    handle.visititems(visitor)
    return sorted(paths)


def _resolve_path(
    paths: Iterable[str], candidates: Iterable[str], *, field: str
) -> str:
    observed = set(paths)
    exact = [candidate for candidate in candidates if candidate in observed]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"ambiguous HDF5 paths for {field}: {exact}")
    suffix = [
        path for path in observed if any(path.endswith("/" + c) for c in candidates)
    ]
    if len(suffix) == 1:
        return suffix[0]
    raise ValueError(
        f"cannot resolve one HDF5 dataset for {field}; candidates={list(candidates)}"
    )


def resolve_layout(handle: h5py.File) -> SourceLayout:
    paths = _dataset_paths(handle)
    if "ep_len" not in paths or "ep_offset" not in paths:
        raise ValueError("HDF5 must contain top-level ep_len and ep_offset datasets")
    pixels_path = _resolve_path(paths, PIXELS_PATH_CANDIDATES, field="pixels")
    position_path = _resolve_path(
        paths, CUBE_POSITION_PATH_CANDIDATES, field="cube position"
    )
    yaw_matches = [path for path in CUBE_YAW_PATH_CANDIDATES if path in paths]
    quat_matches = [path for path in CUBE_QUATERNION_PATH_CANDIDATES if path in paths]
    if len(yaw_matches) > 1 or len(quat_matches) > 1:
        raise ValueError("ambiguous cube orientation datasets")
    if not yaw_matches and not quat_matches:
        raise ValueError("HDF5 must contain cube yaw or quaternion")
    lengths = np.asarray(handle["ep_len"][:], dtype=np.int64)
    offsets = np.asarray(handle["ep_offset"][:], dtype=np.int64)
    if lengths.ndim != 1 or offsets.ndim != 1 or len(lengths) != len(offsets):
        raise ValueError("ep_len and ep_offset must be equal-length vectors")
    if len(lengths) == 0 or np.any(lengths <= 0):
        raise ValueError("episode lengths must be non-empty and positive")
    expected_offsets = np.concatenate(([0], np.cumsum(lengths[:-1], dtype=np.int64)))
    if not np.array_equal(offsets, expected_offsets):
        raise ValueError("ep_offset is not the contiguous prefix sum of ep_len")
    total_steps = int(lengths.sum())
    pixels = handle[pixels_path]
    position = handle[position_path]
    if pixels.shape[0] != total_steps or position.shape[0] != total_steps:
        raise ValueError("pixel/state row count does not equal summed episode lengths")
    if pixels.ndim != 4 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
        raise ValueError("pixels must be uint8 [steps, height, width, 3]")
    if position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("cube position must have shape [steps, 3]")
    orientation_path = yaw_matches[0] if yaw_matches else quat_matches[0]
    if handle[orientation_path].shape[0] != total_steps:
        raise ValueError("cube orientation row count does not equal total steps")
    fixed_shapes = {
        SUCCESS_PATH: (total_steps,),
        EPISODE_INDEX_PATH: (total_steps,),
        STEP_INDEX_PATH: (total_steps,),
        EPISODE_ID_PATH: (total_steps,),
        TARGET_BLOCK_PATH: (total_steps,),
        TARGET_POSITION_PATH: (total_steps, 3),
        TARGET_YAW_PATH: (total_steps, 1),
    }
    for path, expected_shape in fixed_shapes.items():
        if path not in paths or handle[path].shape != expected_shape:
            raise ValueError(f"HDF5 {path} does not have shape {expected_shape}")
    if handle[SUCCESS_PATH].dtype != np.bool_:
        raise ValueError("HDF5 success dataset must be boolean")
    episode_indices = np.asarray(handle[EPISODE_INDEX_PATH][:], dtype=np.int64)
    step_indices = np.asarray(handle[STEP_INDEX_PATH][:], dtype=np.int64)
    row_episode_ids = np.asarray(handle[EPISODE_ID_PATH][:], dtype=np.int64)
    expected_episode_indices = np.repeat(
        np.arange(len(lengths), dtype=np.int64), lengths
    )
    expected_step_indices = np.arange(total_steps, dtype=np.int64) - np.repeat(
        offsets, lengths
    )
    if not np.array_equal(episode_indices, expected_episode_indices):
        raise ValueError("HDF5 ep_idx does not match ep_len/ep_offset")
    if not np.array_equal(step_indices, expected_step_indices):
        raise ValueError("HDF5 step_idx is not contiguous within every episode")
    episode_ids = row_episode_ids[offsets]
    if len(np.unique(episode_ids)) != len(episode_ids):
        raise ValueError("HDF5 publisher episode IDs are not unique")
    if not np.array_equal(row_episode_ids, np.repeat(episode_ids, lengths)):
        raise ValueError("HDF5 publisher episode ID changes within an episode")
    return SourceLayout(
        pixels_path=pixels_path,
        position_path=position_path,
        yaw_path=yaw_matches[0] if yaw_matches else None,
        quaternion_path=quat_matches[0] if quat_matches else None,
        success_path=SUCCESS_PATH,
        target_block_path=TARGET_BLOCK_PATH,
        target_position_path=TARGET_POSITION_PATH,
        target_yaw_path=TARGET_YAW_PATH,
        episode_lengths_path="ep_len",
        episode_offsets_path="ep_offset",
        episode_indices_path=EPISODE_INDEX_PATH,
        step_indices_path=STEP_INDEX_PATH,
        episode_ids_path=EPISODE_ID_PATH,
        total_steps=total_steps,
        episode_count=len(lengths),
        pixel_height=int(pixels.shape[1]),
        pixel_width=int(pixels.shape[2]),
    )


def load_pose_arrays(
    handle: h5py.File, layout: SourceLayout
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.asarray(handle[layout.position_path][:], dtype=np.float64)
    if layout.yaw_path is not None:
        yaw = np.asarray(handle[layout.yaw_path][:], dtype=np.float64).reshape(-1)
    else:
        yaw = quaternion_wxyz_to_yaw(
            np.asarray(handle[layout.quaternion_path][:], dtype=np.float64)
        )
    if len(yaw) != layout.total_steps:
        raise ValueError("cube yaw does not contain exactly one value per step")
    return positions, yaw


def _motion_stratum(translation: float, yaw: float, target_frames: int) -> str:
    translation_band = (
        "large_translation"
        if translation >= LARGE_TRANSLATION_METRES
        else "moderate_translation"
    )
    yaw_band = "large_yaw" if yaw >= LARGE_YAW_RADIANS else "moderate_yaw"
    duration_band = "long" if target_frames >= LONG_TARGET_FRAMES else "short"
    return f"{duration_band}__{translation_band}__{yaw_band}"


def first_goal_position_settled_frame(
    positions: np.ndarray,
    goal_position: np.ndarray,
    *,
    start: int,
    goal: int,
) -> int:
    """Return the end of the first corroborated visit to the attained goal position."""
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape [steps, 3]")
    if start < 0 or goal < start or goal >= len(positions):
        raise ValueError("invalid position-settling interval")
    errors = np.linalg.norm(positions - goal_position, axis=1)
    last_start = goal - STABILITY_FRAMES + 1
    for window_start in range(start, last_start + 1):
        window_end = window_start + STABILITY_FRAMES
        if np.all(
            errors[window_start:window_end]
            <= GOAL_POSITION_SETTLING_TOLERANCE_METRES
        ):
            return window_end - 1
    raise AssertionError("the strict goal suffix must settle inside the wider position gate")


def plan_candidates(
    handle: h5py.File, layout: SourceLayout
) -> tuple[list[Candidate], dict[str, int]]:
    lengths = np.asarray(handle[layout.episode_lengths_path][:], dtype=np.int64)
    offsets = np.asarray(handle[layout.episode_offsets_path][:], dtype=np.int64)
    episode_ids = np.asarray(handle[layout.episode_ids_path][offsets], dtype=np.int64)
    positions, yaw = load_pose_arrays(handle, layout)
    successes = np.asarray(handle[layout.success_path][:], dtype=bool)
    target_blocks = np.asarray(handle[layout.target_block_path][:], dtype=np.int64)
    target_positions = np.asarray(
        handle[layout.target_position_path][:], dtype=np.float64
    )
    target_yaw = np.asarray(
        handle[layout.target_yaw_path][:], dtype=np.float64
    ).reshape(-1)
    candidates: list[Candidate] = []
    exclusions = {
        "too_short": 0,
        "non_finite_pose_or_target": 0,
        "target_changed_before_minimum_future": 0,
        "no_successful_material_settled_future_goal": 0,
        "goal_position_reached_too_early": 0,
    }
    boundary = INPUT_HISTORY_FRAMES
    first_goal = boundary + MIN_TARGET_FRAMES - 1
    for episode_index, (offset_value, length_value, episode_id_value) in enumerate(
        zip(offsets, lengths, episode_ids)
    ):
        offset = int(offset_value)
        length = int(length_value)
        episode_id = int(episode_id_value)
        if length <= first_goal:
            exclusions["too_short"] += 1
            continue
        ep_positions = positions[offset : offset + length]
        ep_yaw = yaw[offset : offset + length]
        ep_successes = successes[offset : offset + length]
        ep_target_blocks = target_blocks[offset : offset + length]
        ep_target_positions = target_positions[offset : offset + length]
        ep_target_yaw = target_yaw[offset : offset + length]
        if not (
            np.isfinite(ep_positions).all()
            and np.isfinite(ep_yaw).all()
            and np.isfinite(ep_target_positions).all()
            and np.isfinite(ep_target_yaw).all()
        ):
            exclusions["non_finite_pose_or_target"] += 1
            continue
        initial_position = ep_positions[boundary - 1]
        initial_yaw = float(ep_yaw[boundary - 1])
        simulator_target_position = ep_target_positions[boundary - 1]
        simulator_target_yaw = float(ep_target_yaw[boundary - 1])
        same_target = (
            np.all(ep_target_positions == simulator_target_position, axis=1)
            & (wrapped_angle_delta(ep_target_yaw, simulator_target_yaw) == 0.0)
            & (ep_target_blocks == 0)
        )
        changed = np.flatnonzero(~same_target[boundary - 1 :])
        target_end = boundary - 1 + int(changed[0]) if len(changed) else length
        if target_end <= first_goal:
            exclusions["target_changed_before_minimum_future"] += 1
            continue
        chosen: tuple[int, float, float, float, float] | None = None
        for goal in range(first_goal, target_end):
            if not ep_successes[goal]:
                continue
            stable_start = goal - STABILITY_FRAMES + 1
            if stable_start < boundary:
                continue
            goal_position = ep_positions[goal]
            goal_yaw = float(ep_yaw[goal])
            translation = float(np.linalg.norm(goal_position - initial_position))
            yaw_delta = float(wrapped_angle_delta(goal_yaw, initial_yaw))
            if translation < MIN_TRANSLATION_METRES or yaw_delta < MIN_YAW_RADIANS:
                continue
            stable_translation = float(
                np.max(
                    np.linalg.norm(
                        ep_positions[stable_start : goal + 1] - goal_position, axis=1
                    )
                )
            )
            stable_yaw = float(
                np.max(wrapped_angle_delta(ep_yaw[stable_start : goal + 1], goal_yaw))
            )
            if (
                stable_translation <= MAX_STABLE_TRANSLATION_METRES
                and stable_yaw <= MAX_STABLE_YAW_RADIANS
            ):
                chosen = (goal, translation, yaw_delta, stable_translation, stable_yaw)
                break
        if chosen is None:
            exclusions["no_successful_material_settled_future_goal"] += 1
            continue
        goal, translation, yaw_delta, stable_translation, stable_yaw = chosen
        first_position_settled = first_goal_position_settled_frame(
            ep_positions,
            ep_positions[goal],
            start=boundary,
            goal=goal,
        )
        position_settled_lead = goal - first_position_settled
        if position_settled_lead > MAX_GOAL_POSITION_SETTLED_LEAD_FRAMES:
            exclusions["goal_position_reached_too_early"] += 1
            continue
        ordinal = len(candidates)
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        candidates.append(
            Candidate(
                ordinal=ordinal,
                sample_id=sample_id,
                episode_index=episode_index,
                episode_id=episode_id,
                episode_offset=offset,
                episode_length=length,
                input_start=0,
                boundary=boundary,
                target_end=goal + 1,
                goal_frame=goal,
                boundary_position=tuple(float(v) for v in initial_position),
                goal_position=tuple(float(v) for v in ep_positions[goal]),
                boundary_yaw=initial_yaw,
                goal_yaw=float(ep_yaw[goal]),
                translation_metres=translation,
                yaw_radians=yaw_delta,
                stable_translation_metres=stable_translation,
                stable_yaw_radians=stable_yaw,
                simulator_target_position=tuple(
                    float(value) for value in simulator_target_position
                ),
                simulator_target_yaw=simulator_target_yaw,
                goal_target_translation_error_metres=float(
                    np.linalg.norm(ep_positions[goal] - simulator_target_position)
                ),
                goal_target_yaw_error_radians=float(
                    wrapped_angle_delta(ep_yaw[goal], simulator_target_yaw)
                ),
                goal_position_first_settled_frame=first_position_settled,
                goal_position_settled_lead_frames=position_settled_lead,
                motion_stratum=_motion_stratum(
                    translation, yaw_delta, goal + 1 - boundary
                ),
            )
        )
    if sum(exclusions.values()) + len(candidates) != layout.episode_count:
        raise AssertionError("candidate/exclusion counts do not reconcile")
    return candidates, exclusions


def dataset_inventory(handle: h5py.File, layout: SourceLayout) -> list[dict[str, Any]]:
    inventory = []
    for path in _dataset_paths(handle):
        item = handle[path]
        inventory.append(
            {"path": path, "shape": list(item.shape), "dtype": str(item.dtype)}
        )
    return inventory


def build_source_report(source_h5: Path) -> dict[str, Any]:
    if source_h5.stat().st_size != RAW_MEMBER_BYTES:
        raise ValueError("extracted HDF5 byte size does not match the fixed Raw member")
    member_digest = hashlib.sha256()
    with source_h5.open("rb") as source:
        for block in iter(lambda: source.read(16 * 1024 * 1024), b""):
            member_digest.update(block)
    if member_digest.hexdigest() != RAW_MEMBER_SHA256:
        raise ValueError("extracted HDF5 SHA-256 does not match the fixed Raw member")
    with h5py.File(source_h5, "r", swmr=True) as handle:
        layout = resolve_layout(handle)
        candidates, exclusions = plan_candidates(handle, layout)
        inventory = dataset_inventory(handle, layout)
    strata: dict[str, int] = {}
    for candidate in candidates:
        strata[candidate.motion_stratum] = strata.get(candidate.motion_stratum, 0) + 1
    candidate_inventory = [candidate_as_dict(candidate) for candidate in candidates]

    def observed_range(values: list[float | int]) -> dict[str, float | int] | None:
        if not values:
            return None
        return {"min": min(values), "max": max(values)}

    report: dict[str, Any] = {
        "schema_version": "task455-raw-source-census/2",
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "raw": {
            "uri": RAW_S3_URI,
            "version_id": RAW_VERSION_ID,
            "archive_bytes": RAW_ARCHIVE_BYTES,
            "archive_sha256": RAW_ARCHIVE_SHA256,
            "archive_etag": RAW_ARCHIVE_ETAG,
            "member": RAW_MEMBER,
            "member_bytes": RAW_MEMBER_BYTES,
            "member_sha256": RAW_MEMBER_SHA256,
            "source_manifest_uri": RAW_SOURCE_MANIFEST_URI,
            "source_manifest_version_id": RAW_SOURCE_MANIFEST_VERSION_ID,
            "source_manifest_bytes": RAW_SOURCE_MANIFEST_BYTES,
            "source_manifest_sha256": RAW_SOURCE_MANIFEST_SHA256,
        },
        "layout": asdict(layout),
        "datasets": inventory,
        "candidate_rule": {
            "eligible_count": len(candidates),
            "exclusions": exclusions,
            "strata": dict(sorted(strata.items())),
            "inventory_sha256": sha256_canonical(candidate_inventory),
            "observed_ranges": {
                "goal_frame": observed_range(
                    [candidate.goal_frame for candidate in candidates]
                ),
                "target_frames": observed_range(
                    [
                        candidate.target_end - candidate.boundary
                        for candidate in candidates
                    ]
                ),
                "translation_metres": observed_range(
                    [candidate.translation_metres for candidate in candidates]
                ),
                "yaw_radians": observed_range(
                    [candidate.yaw_radians for candidate in candidates]
                ),
                "stable_translation_metres": observed_range(
                    [candidate.stable_translation_metres for candidate in candidates]
                ),
                "stable_yaw_radians": observed_range(
                    [candidate.stable_yaw_radians for candidate in candidates]
                ),
                "goal_target_translation_error_metres": observed_range(
                    [
                        candidate.goal_target_translation_error_metres
                        for candidate in candidates
                    ]
                ),
                "goal_target_yaw_error_radians": observed_range(
                    [
                        candidate.goal_target_yaw_error_radians
                        for candidate in candidates
                    ]
                ),
                "goal_position_settled_lead_frames": observed_range(
                    [
                        candidate.goal_position_settled_lead_frames
                        for candidate in candidates
                    ]
                ),
            },
            "first_sample_id": candidates[0].sample_id if candidates else None,
            "last_sample_id": candidates[-1].sample_id if candidates else None,
        },
    }
    report["census_sha256"] = sha256_canonical(report)
    return report


def verify_source_report(source_h5: Path, expected_report: dict[str, Any]):
    actual = build_source_report(source_h5)
    if actual != expected_report:
        raise ValueError(
            "HDF5 schema or deterministic candidate census differs from reference"
        )
    return actual


def candidate_as_dict(candidate: Candidate) -> dict[str, Any]:
    result = asdict(candidate)
    for key in (
        "translation_metres",
        "yaw_radians",
        "stable_translation_metres",
        "stable_yaw_radians",
        "goal_target_translation_error_metres",
        "goal_target_yaw_error_radians",
    ):
        if not math.isfinite(result[key]):
            raise ValueError(f"candidate contains non-finite {key}")
    return result


def select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
) -> list[Candidate]:
    if num_samples is not None and ordinals is not None:
        raise ValueError("num_samples and ordinals are mutually exclusive")
    if num_samples is not None:
        if num_samples <= 0 or num_samples > len(candidates):
            raise ValueError("num_samples must be within the eligible candidate count")
        return candidates[:num_samples]
    if ordinals is None:
        return candidates
    if not ordinals:
        raise ValueError("ordinals must not be empty")
    if ordinals != sorted(set(ordinals)):
        raise ValueError("ordinals must be unique and strictly increasing")
    if ordinals[0] < 0 or ordinals[-1] >= len(candidates):
        raise ValueError("ordinal is outside the eligible candidate count")
    return [candidates[ordinal] for ordinal in ordinals]


def load_gate_b_selection(path: Path, *, source_census_sha256: str) -> list[int]:
    selection = json.loads(path.read_text(encoding="utf-8"))
    if selection.get("schema_version") != "task455-gate-b-selection/1":
        raise ValueError("Gate B selection has the wrong schema version")
    if selection.get("source_census_sha256") != source_census_sha256:
        raise ValueError("Gate B selection is bound to a different source census")
    expected_digest = selection.get("selection_sha256")
    unsigned = {
        key: value for key, value in selection.items() if key != "selection_sha256"
    }
    if expected_digest != sha256_canonical(unsigned):
        raise ValueError("Gate B selection digest does not verify")
    ordinals = selection.get("ordinals")
    samples = selection.get("samples")
    if (
        not isinstance(ordinals, list)
        or not all(
            isinstance(value, int) and not isinstance(value, bool) for value in ordinals
        )
        or selection.get("count") != len(ordinals)
        or not isinstance(samples, list)
        or len(samples) != len(ordinals)
        or [item.get("candidate", {}).get("ordinal") for item in samples] != ordinals
    ):
        raise ValueError("Gate B selection structure does not match its ordinal list")
    return ordinals
