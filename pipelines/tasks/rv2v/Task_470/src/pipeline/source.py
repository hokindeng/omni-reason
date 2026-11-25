"""Read and validate the pinned LeWM Two-Rooms HDF5 source."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  Registers the source Blosc filter.
import numpy as np

from .config import (
    CANONICAL_ROUTE_SPEED,
    CANDIDATE_INVENTORY_SCHEMA,
    COLLISION_DOOR_MARGIN,
    DATASET,
    DOOR_CENTER_Y,
    DOOR_HALF_EXTENT,
    DOOR_MAX_Y,
    DOOR_MIN_Y,
    EXPECTED_CANDIDATES,
    EXPECTED_DATASETS,
    EXPECTED_EPISODES,
    EXPECTED_STEPS,
    FPS,
    HISTORY_FRAMES,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    MAX_SOURCE_FUTURE_FRAMES,
    MAX_TARGET_FRAMES,
    OWNER_TAG_VALUE,
    RAW_PREFIX,
    RENDERER_POLICY,
    ROUTE_POLICY,
    SELECTION_POLICY,
    SOURCE_HDF5_BYTES,
    SOURCE_HDF5_SHA256,
    SOURCE_HEIGHT,
    SOURCE_PAYLOAD_BYTES,
    SOURCE_PAYLOAD_KEY,
    SOURCE_PAYLOAD_SHA256,
    SOURCE_PAYLOAD_VERSION_ID,
    SOURCE_REVISION,
    SOURCE_WIDTH,
    SUCCESS_DISTANCE_EXCLUSIVE,
    TARGET_HEIGHT,
    TARGET_WIDTH,
    WALL_CENTER_X,
)
from .inventory import Candidate, load_source_inventory
from .route import CanonicalRoute, plan_canonical_route, render_position, render_route


@dataclass(frozen=True)
class FrameBundle:
    history: np.ndarray
    source_future: np.ndarray
    input_frames: np.ndarray
    target_frames: np.ndarray
    reference_frame: np.ndarray
    route: CanonicalRoute
    history_sha256: str
    source_future_sha256: str
    target_sha256: str
    reference_frame_sha256: str
    reference_renderer_distance: dict[str, float]


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()


def _distribution(values: list[int | float]) -> dict[str, int | float] | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {"min": ordered[0], "median": median, "max": ordered[-1]}


def _validate_layout(handle: h5py.File, *, fixture_mode: bool) -> dict[str, Any]:
    names = set(handle.keys())
    if names != set(EXPECTED_DATASETS):
        raise ValueError(f"Task 470 HDF5 datasets differ: {sorted(names)}")
    steps = int(handle["pixels"].shape[0])
    episodes = int(handle["ep_len"].shape[0])
    for name, dataset in handle.items():
        expected_first = episodes if name in {"ep_len", "ep_offset"} else steps
        if int(dataset.shape[0]) != expected_first:
            raise ValueError(f"Task 470 HDF5 first dimension differs: {name}")
    pixels = handle["pixels"]
    if tuple(pixels.shape[1:]) != (SOURCE_HEIGHT, SOURCE_WIDTH, 3):
        raise ValueError("Task 470 pixel geometry differs")
    if str(pixels.dtype) != "uint8":
        raise ValueError("Task 470 pixels must be uint8")
    if not fixture_mode:
        if steps != EXPECTED_STEPS or episodes != EXPECTED_EPISODES:
            raise ValueError("Task 470 real source census differs")
        for name, (shape, dtype) in EXPECTED_DATASETS.items():
            dataset = handle[name]
            if list(dataset.shape) != shape or str(dataset.dtype) != dtype:
                raise ValueError(f"Task 470 source schema differs for {name}")

    lengths = np.asarray(handle["ep_len"][:], dtype=np.int64)
    offsets = np.asarray(handle["ep_offset"][:], dtype=np.int64)
    if (
        lengths.size == 0
        or np.any(lengths <= 0)
        or int(offsets[0]) != 0
        or not np.array_equal(np.diff(offsets), lengths[:-1])
        or int(offsets[-1] + lengths[-1]) != steps
    ):
        raise ValueError("Task 470 episode length/offset invariants differ")
    starts = offsets
    ends = offsets + lengths - 1
    expected_episode = np.arange(episodes, dtype=np.int64)
    episode_idx = handle["ep_idx"]
    step_idx = handle["step_idx"]
    if not (
        np.array_equal(episode_idx[starts], expected_episode)
        and np.array_equal(episode_idx[ends], expected_episode)
        and np.all(step_idx[starts] == 0)
        and np.array_equal(step_idx[ends], lengths - 1)
    ):
        raise ValueError("Task 470 episode/step boundary indices differ")

    return {
        "steps": steps,
        "episodes": episodes,
        "lengths": lengths,
        "offsets": offsets,
    }


def _validate_sampling_layout(handle: h5py.File, *, fixture_mode: bool) -> None:
    if set(handle.keys()) != set(EXPECTED_DATASETS):
        raise ValueError("Task 470 sampling HDF5 datasets differ")
    pixels = handle["pixels"]
    if tuple(pixels.shape[1:]) != (SOURCE_HEIGHT, SOURCE_WIDTH, 3):
        raise ValueError("Task 470 sampling pixel geometry differs")
    if not fixture_mode:
        for name, (shape, dtype) in EXPECTED_DATASETS.items():
            dataset = handle[name]
            if list(dataset.shape) != shape or str(dataset.dtype) != dtype:
                raise ValueError(f"Task 470 sampling schema differs for {name}")


def _validate_real_values(handle: h5py.File, layout: dict[str, Any]) -> None:
    lengths = layout["lengths"]
    offsets = layout["offsets"]
    starts = offsets
    ends = offsets + lengths - 1
    action = np.asarray(handle["action"][:], dtype=np.float64)
    action_nonfinite = np.flatnonzero(~np.isfinite(action).all(axis=1))
    if not (
        np.array_equal(action_nonfinite, ends)
        and np.isnan(action[action_nonfinite]).all()
    ):
        raise ValueError("Task 470 action terminal-sentinel pattern differs")
    reward = np.asarray(handle["reward"][:], dtype=np.float64)
    reward_nonfinite = np.flatnonzero(~np.isfinite(reward))
    if not (
        np.array_equal(reward_nonfinite, starts)
        and np.isnan(reward[reward_nonfinite]).all()
    ):
        raise ValueError("Task 470 reward reset-sentinel pattern differs")
    for name in (
        "distance_to_target",
        "observation",
        "pos_agent",
        "pos_target",
        "proprio",
        "render_time",
    ):
        dataset = handle[name]
        for start in range(0, len(dataset), 65_536):
            if not np.isfinite(dataset[start : start + 65_536]).all():
                raise ValueError(f"Task 470 source {name} contains non-finite values")
    if (
        int(lengths.min()) != 31
        or float(np.median(lengths)) != 101.0
        or int(lengths.max()) != 101
    ):
        raise ValueError("Task 470 episode-length census differs")


def validate_source_provenance(
    provenance_path: Path,
    hdf5_path: Path,
    *,
    verify_hdf5_sha256: bool,
) -> dict[str, Any]:
    import json

    record = json.loads(provenance_path.read_text(encoding="utf-8"))
    expected = {
        "schema_version": "task470-source-provenance/1",
        "source_revision": SOURCE_REVISION,
        "payload_version_id": SOURCE_PAYLOAD_VERSION_ID,
        "payload_bytes": SOURCE_PAYLOAD_BYTES,
        "payload_sha256": SOURCE_PAYLOAD_SHA256,
        "hdf5_bytes": SOURCE_HDF5_BYTES,
        "hdf5_sha256": SOURCE_HDF5_SHA256,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Task 470 source provenance differs for {key}")
    if hdf5_path.stat().st_size != SOURCE_HDF5_BYTES:
        raise ValueError("Task 470 HDF5 byte size differs from provenance")
    if verify_hdf5_sha256 and sha256_file(hdf5_path) != SOURCE_HDF5_SHA256:
        raise ValueError("Task 470 HDF5 SHA-256 differs from provenance")
    return record


def validate_source_inventory_record(record: dict[str, Any]) -> None:
    dataset = record.get("dataset", {})
    snapshot = record.get("raw_snapshot", {})
    hdf5 = record.get("hdf5", {})
    if (
        record.get("complete") is not True
        or dataset.get("id") != DATASET
        or dataset.get("revision") != SOURCE_REVISION
        or snapshot.get("prefix") != RAW_PREFIX
        or snapshot.get("object_count") != 4
        or snapshot.get("total_bytes") != 3_425_943_261
        or snapshot.get("server_side_encryption") != "AES256"
        or snapshot.get("delete_markers") != 0
        or snapshot.get("multipart_upload_residue") != 0
        or snapshot.get("required_tags")
        != {
            "Owner": OWNER_TAG_VALUE,
            "Task": "Task_470",
            "Stage": "Raw",
            "Dataset": "lewm-tworooms",
        }
        or hdf5.get("decompressed_bytes") != SOURCE_HDF5_BYTES
        or hdf5.get("sha256") != SOURCE_HDF5_SHA256
        or hdf5.get("episode_count") != EXPECTED_EPISODES
        or hdf5.get("step_count") != EXPECTED_STEPS
    ):
        raise ValueError("Task 470 source inventory facts differ")
    matches = [
        item
        for item in snapshot.get("objects", [])
        if item.get("key") == SOURCE_PAYLOAD_KEY
    ]
    if len(matches) != 1 or any(
        matches[0].get(key) != value
        for key, value in {
            "version_id": SOURCE_PAYLOAD_VERSION_ID,
            "size": SOURCE_PAYLOAD_BYTES,
            "sha256": SOURCE_PAYLOAD_SHA256,
        }.items()
    ):
        raise ValueError("Task 470 source payload inventory facts differ")


def build_candidate_inventory(
    *,
    hdf5_path: Path,
    source_inventory_path: Path,
    fixture_mode: bool = False,
    source_hdf5_sha256: str | None = None,
) -> dict[str, Any]:
    source_inventory = load_source_inventory(source_inventory_path)
    if not fixture_mode:
        validate_source_inventory_record(source_inventory)
        if source_hdf5_sha256 != SOURCE_HDF5_SHA256:
            raise ValueError(
                "real candidate inventory requires the pinned HDF5 SHA-256"
            )

    with h5py.File(hdf5_path, "r") as handle:
        layout = _validate_layout(handle, fixture_mode=fixture_mode)
        if not fixture_mode:
            _validate_real_values(handle, layout)
        lengths = layout["lengths"]
        offsets = layout["offsets"]
        positions = np.asarray(handle["pos_agent"][:], dtype=np.float64)
        targets = np.asarray(handle["pos_target"][:], dtype=np.float64)
        distances = np.asarray(handle["distance_to_target"][:], dtype=np.float64)
        terminated = np.asarray(handle["terminated"][:], dtype=np.bool_)

        candidates: list[Candidate] = []
        exclusions: list[dict[str, Any]] = []
        source_future_lengths: list[int] = []
        source_crossing_steps: list[int] = []
        source_crossing_y_values: list[float] = []
        final_distances: list[float] = []
        direction_counts = {"left-to-right": 0, "right-to-left": 0}

        for episode_index, (episode_length, episode_offset) in enumerate(
            zip(lengths.tolist(), offsets.tolist())
        ):
            episode_length = int(episode_length)
            episode_offset = int(episode_offset)
            stop = episode_offset + episode_length
            episode_positions = positions[episode_offset:stop]
            episode_targets = targets[episode_offset:stop]
            if episode_length <= HISTORY_FRAMES:
                exclusions.append(
                    {
                        "episode_index": episode_index,
                        "episode_length": episode_length,
                        "reason": "insufficient-history",
                    }
                )
                continue
            if not np.allclose(
                episode_targets, episode_targets[0], rtol=0.0, atol=1e-6
            ):
                exclusions.append(
                    {
                        "episode_index": episode_index,
                        "episode_length": episode_length,
                        "reason": "target-drift",
                    }
                )
                continue
            start_side = -1 if episode_positions[0, 0] < WALL_CENTER_X else 1
            goal_side = -1 if episode_targets[0, 0] < WALL_CENTER_X else 1
            if start_side == goal_side:
                exclusions.append(
                    {
                        "episode_index": episode_index,
                        "episode_length": episode_length,
                        "reason": "same-room-goal",
                    }
                )
                continue
            final_side = -1 if episode_positions[-1, 0] < WALL_CENTER_X else 1
            final_distance = float(distances[stop - 1])
            if (
                final_side != goal_side
                or final_distance >= SUCCESS_DISTANCE_EXCLUSIVE
                or not bool(terminated[stop - 1])
            ):
                exclusions.append(
                    {
                        "episode_index": episode_index,
                        "episode_length": episode_length,
                        "reason": "unsuccessful-final-state",
                        "terminated": bool(terminated[stop - 1]),
                        "final_goal_distance": round(final_distance, 6),
                        "final_side": final_side,
                        "goal_side": goal_side,
                    }
                )
                continue
            crossing_local = next(
                (
                    step
                    for step in range(1, episode_length)
                    if (-1 if episode_positions[step, 0] < WALL_CENTER_X else 1)
                    == goal_side
                ),
                None,
            )
            if crossing_local is None:
                exclusions.append(
                    {
                        "episode_index": episode_index,
                        "episode_length": episode_length,
                        "reason": "no-room-crossing",
                    }
                )
                continue
            crossing_y = float(episode_positions[crossing_local, 1])
            if not DOOR_MIN_Y <= crossing_y <= DOOR_MAX_Y:
                exclusions.append(
                    {
                        "episode_index": episode_index,
                        "episode_length": episode_length,
                        "reason": "invalid-doorway-crossing",
                        "source_crossing_step": crossing_local,
                        "source_crossing_y": round(crossing_y, 6),
                    }
                )
                continue

            source_future_start = max(
                HISTORY_FRAMES, episode_length - MAX_SOURCE_FUTURE_FRAMES
            )
            if crossing_local < source_future_start:
                exclusions.append(
                    {
                        "episode_index": episode_index,
                        "episode_length": episode_length,
                        "reason": "crossing-before-retained-source-future",
                        "source_crossing_step": crossing_local,
                        "source_future_start_step": source_future_start,
                    }
                )
                continue

            candidate = Candidate(
                index=episode_index,
                episode_index=episode_index,
                episode_length=episode_length,
                episode_offset=episode_offset,
                history_start_step=source_future_start - HISTORY_FRAMES,
                history_end_step=source_future_start - 1,
                source_future_start_step=source_future_start,
                source_future_end_step=episode_length - 1,
                reference_goal_step=episode_length - 1,
                source_crossing_step=crossing_local,
                source_crossing_y=round(crossing_y, 6),
                start_side=start_side,
                goal_side=goal_side,
                final_goal_distance=round(final_distance, 6),
            )
            candidate.validate()
            candidates.append(candidate)
            source_future_lengths.append(candidate.source_future_frames)
            source_crossing_steps.append(crossing_local)
            source_crossing_y_values.append(candidate.source_crossing_y)
            final_distances.append(candidate.final_goal_distance)
            direction_counts[
                "left-to-right" if start_side == -1 else "right-to-left"
            ] += 1

    complete = not fixture_mode
    full_eligible = (
        complete
        and len(candidates) == EXPECTED_CANDIDATES
        and len(candidates) + len(exclusions) == EXPECTED_EPISODES
        and source_hdf5_sha256 == SOURCE_HDF5_SHA256
    )
    return {
        "schema_version": CANDIDATE_INVENTORY_SCHEMA,
        "inventory_sha256": "",
        "source_inventory_sha256": source_inventory["inventory_sha256"],
        "source_hdf5_sha256": source_hdf5_sha256 or "fixture",
        "selection_policy": SELECTION_POLICY,
        "parameters": {
            "history_frames": HISTORY_FRAMES,
            "maximum_source_future_frames": MAX_SOURCE_FUTURE_FRAMES,
            "success_distance_exclusive": SUCCESS_DISTANCE_EXCLUSIVE,
            "source_doorway_y_inclusive": [DOOR_MIN_Y, DOOR_MAX_Y],
            "canonical_route_policy": ROUTE_POLICY,
            "canonical_route_speed_pixels_per_frame": CANONICAL_ROUTE_SPEED,
            "canonical_doorway_center": [WALL_CENTER_X, DOOR_CENTER_Y],
            "maximum_target_frames": MAX_TARGET_FRAMES,
        },
        "complete": complete,
        "full_generation_eligible": full_eligible,
        "candidate_count": len(candidates),
        "excluded_episode_count": len(exclusions),
        "summary": {
            "fps": FPS,
            "episode_count": int(layout["episodes"]),
            "step_count": int(layout["steps"]),
            "candidate_count": len(candidates),
            "source_future_frames": _distribution(source_future_lengths),
            "source_crossing_step": _distribution(source_crossing_steps),
            "source_crossing_y": _distribution(source_crossing_y_values),
            "final_goal_distance": _distribution(final_distances),
            "direction_counts": direction_counts,
            "input_geometry": [INPUT_WIDTH, INPUT_HEIGHT],
            "reference_geometry": [SOURCE_WIDTH, SOURCE_HEIGHT],
            "target_geometry": [TARGET_WIDTH, TARGET_HEIGHT],
            "door": {
                "center_y": DOOR_CENTER_Y,
                "half_extent": DOOR_HALF_EXTENT,
                "collision_margin": COLLISION_DOOR_MARGIN,
            },
            "canonical_target": {
                "route_policy": ROUTE_POLICY,
                "renderer_policy": RENDERER_POLICY,
                "speed_pixels_per_frame": CANONICAL_ROUTE_SPEED,
                "maximum_frames": MAX_TARGET_FRAMES,
            },
        },
        "candidates": [candidate.as_dict() for candidate in candidates],
        "excluded_episodes": exclusions,
    }


class Task470Source:
    def __init__(self, path: Path, *, fixture_mode: bool = False) -> None:
        self.path = path
        self.fixture_mode = fixture_mode
        self.handle: h5py.File | None = None

    def __enter__(self) -> "Task470Source":
        self.handle = h5py.File(self.path, "r")
        _validate_sampling_layout(self.handle, fixture_mode=self.fixture_mode)
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def read_candidate(self, candidate: Candidate) -> FrameBundle:
        candidate.validate()
        if self.handle is None:
            raise RuntimeError("Task470Source must be used as a context manager")
        offset = candidate.episode_offset
        history = np.asarray(
            self.handle["pixels"][
                offset + candidate.history_start_step : offset
                + candidate.history_end_step
                + 1
            ],
            dtype=np.uint8,
        )
        source_future = np.asarray(
            self.handle["pixels"][
                offset + candidate.source_future_start_step : offset
                + candidate.source_future_end_step
                + 1
            ],
            dtype=np.uint8,
        )
        if history.shape != (HISTORY_FRAMES, SOURCE_HEIGHT, SOURCE_WIDTH, 3):
            raise ValueError("Task 470 history frame bundle differs")
        if source_future.shape != (
            candidate.source_future_frames,
            SOURCE_HEIGHT,
            SOURCE_WIDTH,
            3,
        ):
            raise ValueError("Task 470 source future frame bundle differs")
        start_position = np.asarray(
            self.handle["pos_agent"][offset + candidate.history_end_step],
            dtype=np.float32,
        )
        goal_position = np.asarray(
            self.handle["pos_agent"][offset + candidate.reference_goal_step],
            dtype=np.float32,
        )
        route = plan_canonical_route(start_position, goal_position)
        target = render_route(route)
        goal = source_future[-1].copy()
        rendered_goal = render_position(goal_position)
        delta = np.abs(goal.astype(np.int16) - rendered_goal.astype(np.int16))
        reference_renderer_distance = {
            "mae": round(float(delta.mean()), 6),
            "p99": round(float(np.percentile(delta, 99)), 6),
            "max": float(delta.max()),
        }
        if (
            reference_renderer_distance["mae"] > 0.5
            or reference_renderer_distance["p99"] > 2.0
        ):
            raise ValueError(
                "Task 470 fixed renderer differs from the source terminal frame"
            )
        return FrameBundle(
            history=history,
            source_future=source_future,
            input_frames=history.copy(),
            target_frames=target,
            reference_frame=goal,
            route=route,
            history_sha256=sha256_array(history),
            source_future_sha256=sha256_array(source_future),
            target_sha256=sha256_array(target),
            reference_frame_sha256=sha256_array(goal),
            reference_renderer_distance=reference_renderer_distance,
        )


__all__ = [
    "FrameBundle",
    "Task470Source",
    "build_candidate_inventory",
    "sha256_file",
    "validate_source_inventory_record",
    "validate_source_provenance",
]
