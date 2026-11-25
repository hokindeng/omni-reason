"""Read and validate the pinned LeWM PushT HDF5 source."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  Registers the source Blosc filter.
import numpy as np

from .config import (
    BLOCK_ANGLE_RADIUS_PIXELS,
    CANDIDATE_INVENTORY_SCHEMA,
    DATASET,
    EXPECTED_DATASETS,
    EXPECTED_EPISODES,
    EXPECTED_STEPS,
    FPS,
    FUTURE_FRAMES,
    HISTORY_FRAMES,
    INPUT_HEIGHT,
    INPUT_WIDTH,
    MIN_BLOCK_POSE_CHANGE_SCORE,
    OWNER_TAG_VALUE,
    RAW_PREFIX,
    SELECTION_POLICY,
    SOURCE_HDF5_BYTES,
    SOURCE_HEIGHT,
    SOURCE_PAYLOAD_BYTES,
    SOURCE_PAYLOAD_KEY,
    SOURCE_PAYLOAD_SHA256,
    SOURCE_PAYLOAD_VERSION_ID,
    SOURCE_REVISION,
    SOURCE_WIDTH,
    TARGET_HEIGHT,
    TARGET_WIDTH,
)
from .inventory import Candidate, load_source_inventory


@dataclass(frozen=True)
class FrameBundle:
    history: np.ndarray
    future: np.ndarray
    input_frames: np.ndarray
    target_frames: np.ndarray
    reference_frame: np.ndarray
    history_sha256: str
    future_sha256: str
    goal_frame_sha256: str


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()


def _wrapped_angle_delta(value: np.ndarray) -> np.ndarray:
    return np.abs(np.arctan2(np.sin(value), np.cos(value)))


def _validate_layout(handle: h5py.File, *, fixture_mode: bool) -> dict[str, Any]:
    names = set(handle.keys())
    if names != set(EXPECTED_DATASETS):
        raise ValueError(f"Task 453 HDF5 datasets differ: {sorted(names)}")
    steps = int(handle["pixels"].shape[0])
    episodes = int(handle["ep_len"].shape[0])
    for name, dataset in handle.items():
        if name in {"ep_len", "ep_offset"}:
            if dataset.shape[0] != episodes:
                raise ValueError(f"episode dataset length differs: {name}")
        elif dataset.shape[0] != steps:
            raise ValueError(f"step dataset length differs: {name}")
    pixels = handle["pixels"]
    if tuple(pixels.shape[1:]) != (SOURCE_HEIGHT, SOURCE_WIDTH, 3):
        raise ValueError("Task 453 pixel geometry differs")
    if str(pixels.dtype) != "uint8":
        raise ValueError("Task 453 pixels must be uint8")
    if not fixture_mode:
        if steps != EXPECTED_STEPS or episodes != EXPECTED_EPISODES:
            raise ValueError("Task 453 real source census differs")
        for name, (shape, dtype) in EXPECTED_DATASETS.items():
            dataset = handle[name]
            if list(dataset.shape) != shape or str(dataset.dtype) != dtype:
                raise ValueError(f"Task 453 source schema differs for {name}")

    lengths = handle["ep_len"][:].astype(np.int64)
    offsets = handle["ep_offset"][:].astype(np.int64)
    if (
        lengths.size == 0
        or np.any(lengths <= 0)
        or int(offsets[0]) != 0
        or not np.array_equal(np.diff(offsets), lengths[:-1])
        or int(offsets[-1] + lengths[-1]) != steps
    ):
        raise ValueError("Task 453 episode length/offset invariants differ")
    starts = offsets
    ends = offsets + lengths - 1
    expected_episode = np.arange(episodes, dtype=np.int64)
    episode_idx = handle["episode_idx"]
    step_idx = handle["step_idx"]
    if not (
        np.array_equal(episode_idx[starts], expected_episode)
        and np.array_equal(episode_idx[ends], expected_episode)
        and np.all(step_idx[starts] == 0)
        and np.array_equal(step_idx[ends], lengths - 1)
    ):
        raise ValueError("Task 453 episode/step boundary indices differ")
    return {
        "steps": steps,
        "episodes": episodes,
        "lengths": lengths,
        "offsets": offsets,
    }


def validate_source_provenance(
    provenance_path: Path,
    hdf5_path: Path,
    *,
    verify_hdf5_sha256: bool,
) -> dict[str, Any]:
    record = json.loads(provenance_path.read_text(encoding="utf-8"))
    expected = {
        "schema_version": "task453-source-provenance/1",
        "source_revision": SOURCE_REVISION,
        "payload_version_id": SOURCE_PAYLOAD_VERSION_ID,
        "payload_bytes": SOURCE_PAYLOAD_BYTES,
        "payload_sha256": SOURCE_PAYLOAD_SHA256,
        "hdf5_bytes": SOURCE_HDF5_BYTES,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"Task 453 source provenance differs for {key}")
    if hdf5_path.stat().st_size != int(record["hdf5_bytes"]):
        raise ValueError("Task 453 HDF5 byte size differs from provenance")
    if verify_hdf5_sha256 and sha256_file(hdf5_path) != record.get("hdf5_sha256"):
        raise ValueError("Task 453 HDF5 SHA-256 differs from provenance")
    return record


def validate_source_inventory_record(record: dict[str, Any]) -> None:
    """Check the frozen inventory describes the exact Gate A source."""
    dataset = record.get("dataset", {})
    snapshot = record.get("raw_snapshot", {})
    hdf5 = record.get("hdf5", {})
    if (
        record.get("complete") is not True
        or dataset.get("id") != DATASET
        or dataset.get("revision") != SOURCE_REVISION
        or snapshot.get("prefix") != RAW_PREFIX
        or snapshot.get("object_count") != 4
        or snapshot.get("total_bytes") != 13_136_253_343
        or snapshot.get("server_side_encryption") != "AES256"
        or snapshot.get("delete_markers") != 0
        or snapshot.get("multipart_upload_residue") != 0
        or snapshot.get("required_tags")
        != {
            "Owner": OWNER_TAG_VALUE,
            "Task": "Task_453",
            "Stage": "Raw",
            "Dataset": "lewm-pusht",
        }
        or hdf5.get("decompressed_bytes") != SOURCE_HDF5_BYTES
        or hdf5.get("episode_count") != EXPECTED_EPISODES
        or hdf5.get("step_count") != EXPECTED_STEPS
    ):
        raise ValueError("Task 453 source inventory facts differ")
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
        raise ValueError("Task 453 source payload inventory facts differ")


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
        if (
            source_hdf5_sha256 is None
            or len(source_hdf5_sha256) != 64
            or any(character not in "0123456789abcdef" for character in source_hdf5_sha256)
        ):
            raise ValueError("real candidate inventory requires the verified HDF5 SHA-256")
    with h5py.File(hdf5_path, "r") as handle:
        layout = _validate_layout(handle, fixture_mode=fixture_mode)
        lengths = layout["lengths"]
        offsets = layout["offsets"]
        states = handle["state"][:].astype(np.float64)
        if not np.isfinite(states).all():
            raise ValueError("Task 453 source state contains non-finite values")
        if not fixture_mode:
            for name in ("action", "proprio"):
                dataset = handle[name]
                for start in range(0, len(dataset), 65_536):
                    if not np.isfinite(dataset[start : start + 65_536]).all():
                        raise ValueError(
                            f"Task 453 source {name} contains non-finite values"
                        )
            if (
                int(lengths.min()) != 49
                or int(np.median(lengths)) != 123
                or int(lengths.max()) != 246
            ):
                raise ValueError("Task 453 episode-length census differs")
        candidates: list[Candidate] = []
        exclusions: list[dict[str, Any]] = []
        for episode_index, (episode_length, episode_offset) in enumerate(
            zip(lengths.tolist(), offsets.tolist())
        ):
            first_boundary = HISTORY_FRAMES - 1
            last_boundary = episode_length - FUTURE_FRAMES - 1
            if last_boundary < first_boundary:
                exclusions.append(
                    {
                        "episode_index": episode_index,
                        "episode_length": episode_length,
                        "reason": "insufficient-history-plus-future",
                    }
                )
                continue
            boundaries = np.arange(first_boundary, last_boundary + 1, dtype=np.int64)
            current = states[episode_offset + boundaries]
            goals = states[episode_offset + boundaries + FUTURE_FRAMES]
            translations = np.linalg.norm(goals[:, 2:4] - current[:, 2:4], axis=1)
            angles = _wrapped_angle_delta(goals[:, 4] - current[:, 4])
            scores = translations + BLOCK_ANGLE_RADIUS_PIXELS * angles
            local_index = int(np.argmax(scores))
            boundary = int(boundaries[local_index])
            best_translation = round(float(translations[local_index]), 6)
            best_angle = round(float(angles[local_index]), 6)
            best_score = round(float(scores[local_index]), 6)
            if best_score <= MIN_BLOCK_POSE_CHANGE_SCORE:
                exclusions.append(
                    {
                        "episode_index": episode_index,
                        "episode_length": int(episode_length),
                        "reason": "insufficient-max-block-pose-change",
                        "max_block_translation_pixels": best_translation,
                        "max_block_angle_radians": best_angle,
                        "max_pose_change_score": best_score,
                    }
                )
                continue
            candidates.append(
                Candidate(
                    # Keep the raw episode identity stable when semantic
                    # exclusions create gaps in the eligible sample census.
                    index=episode_index,
                    episode_index=episode_index,
                    episode_length=int(episode_length),
                    episode_offset=int(episode_offset),
                    history_start_step=boundary - HISTORY_FRAMES + 1,
                    history_end_step=boundary,
                    target_start_step=boundary + 1,
                    target_end_step=boundary + FUTURE_FRAMES,
                    goal_step=boundary + FUTURE_FRAMES,
                    block_translation_pixels=best_translation,
                    block_angle_radians=best_angle,
                    pose_change_score=best_score,
                )
            )
    candidate_lengths = [item.episode_length for item in candidates]
    scores = [item.pose_change_score for item in candidates]
    full_eligible = (
        not fixture_mode
        and len(candidates) + len(exclusions) == EXPECTED_EPISODES
        and all(
            item["reason"] == "insufficient-max-block-pose-change"
            for item in exclusions
        )
    )
    return {
        "schema_version": CANDIDATE_INVENTORY_SCHEMA,
        "inventory_sha256": "",
        "source_inventory_sha256": source_inventory["inventory_sha256"],
        "source_hdf5_sha256": source_hdf5_sha256 or "fixture",
        "selection_policy": SELECTION_POLICY,
        "parameters": {
            "history_frames": HISTORY_FRAMES,
            "future_frames": FUTURE_FRAMES,
            "minimum_block_pose_change_score_exclusive": (
                MIN_BLOCK_POSE_CHANGE_SCORE
            ),
        },
        "complete": not fixture_mode,
        "full_generation_eligible": full_eligible,
        "candidate_count": len(candidates),
        "excluded_episode_count": len(exclusions),
        "summary": {
            "fps": FPS,
            "episode_count": int(layout["episodes"]),
            "step_count": int(layout["steps"]),
            "candidate_episode_length_min": min(candidate_lengths),
            "candidate_episode_length_max": max(candidate_lengths),
            "pose_change_score_min": min(scores),
            "pose_change_score_max": max(scores),
        },
        "candidates": [item.as_dict() for item in candidates],
        "excluded_episodes": exclusions,
    }


class Task453Source:
    def __init__(self, path: Path, *, fixture_mode: bool = False) -> None:
        self.path = path
        self.fixture_mode = fixture_mode
        self.handle = h5py.File(path, "r")
        self.layout = _validate_layout(self.handle, fixture_mode=fixture_mode)

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> "Task453Source":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read_candidate(self, candidate: Candidate) -> FrameBundle:
        lengths = self.layout["lengths"]
        offsets = self.layout["offsets"]
        if not 0 <= candidate.episode_index < len(lengths):
            raise ValueError("candidate episode is outside the source")
        if (
            int(lengths[candidate.episode_index]) != candidate.episode_length
            or int(offsets[candidate.episode_index]) != candidate.episode_offset
        ):
            raise ValueError("candidate episode identity differs from source")
        if (
            candidate.history_end_step - candidate.history_start_step + 1
            != HISTORY_FRAMES
            or candidate.target_end_step - candidate.target_start_step + 1
            != FUTURE_FRAMES
            or candidate.goal_step != candidate.target_end_step
            or candidate.target_start_step != candidate.history_end_step + 1
            or candidate.target_end_step >= candidate.episode_length
        ):
            raise ValueError("candidate temporal contract differs")

        offset = candidate.episode_offset
        state = self.handle["state"]
        current_state = state[offset + candidate.history_end_step].astype(np.float64)
        goal_state = state[offset + candidate.goal_step].astype(np.float64)
        translation = float(np.linalg.norm(goal_state[2:4] - current_state[2:4]))
        angle = float(_wrapped_angle_delta(goal_state[4] - current_state[4]))
        score = translation + BLOCK_ANGLE_RADIUS_PIXELS * angle
        if not (
            math.isclose(translation, candidate.block_translation_pixels, abs_tol=1e-5)
            and math.isclose(angle, candidate.block_angle_radians, abs_tol=1e-5)
            and math.isclose(score, candidate.pose_change_score, abs_tol=1e-5)
        ):
            raise ValueError("candidate pose-change facts differ from source")

        pixels = self.handle["pixels"]
        history = pixels[
            offset + candidate.history_start_step : offset + candidate.history_end_step + 1
        ]
        future = pixels[
            offset + candidate.target_start_step : offset + candidate.target_end_step + 1
        ]
        expected_history = (HISTORY_FRAMES, SOURCE_HEIGHT, SOURCE_WIDTH, 3)
        expected_future = (FUTURE_FRAMES, TARGET_HEIGHT, TARGET_WIDTH, 3)
        if history.shape != expected_history or future.shape != expected_future:
            raise ValueError("candidate frame shapes differ")
        goal = future[-1]
        input_frames = history
        if input_frames.shape != (HISTORY_FRAMES, INPUT_HEIGHT, INPUT_WIDTH, 3):
            raise ValueError("Task 453 history-only Input construction differs")
        return FrameBundle(
            history=history,
            future=future,
            input_frames=np.ascontiguousarray(input_frames),
            target_frames=np.ascontiguousarray(future),
            reference_frame=np.ascontiguousarray(goal),
            history_sha256=sha256_array(history),
            future_sha256=sha256_array(future),
            goal_frame_sha256=sha256_array(goal),
        )


__all__ = [
    "FrameBundle",
    "Task453Source",
    "build_candidate_inventory",
    "sha256_array",
    "sha256_file",
    "validate_source_provenance",
    "validate_source_inventory_record",
]
