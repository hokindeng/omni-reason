"""Content-addressed source and candidate inventories for Task 470."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    CANONICAL_ROUTE_SPEED,
    CANDIDATE_INVENTORY_SCHEMA,
    DOOR_CENTER_Y,
    DOOR_MAX_Y,
    DOOR_MIN_Y,
    EXPECTED_CANDIDATES,
    EXPECTED_EPISODES,
    HISTORY_FRAMES,
    MAX_SOURCE_FUTURE_FRAMES,
    MAX_TARGET_FRAMES,
    ROUTE_POLICY,
    SELECTION_POLICY,
    SOURCE_HDF5_SHA256,
    SOURCE_INVENTORY_SCHEMA,
    SUCCESS_DISTANCE_EXCLUSIVE,
    WALL_CENTER_X,
)


def canonical_digest(record: dict[str, Any], digest_field: str) -> str:
    payload = dict(record)
    payload.pop(digest_field, None)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"inventory must be a JSON object: {path}")
    return value


def load_source_inventory(path: Path) -> dict[str, Any]:
    record = _read_json(path)
    if record.get("schema_version") != SOURCE_INVENTORY_SCHEMA:
        raise ValueError("Task 470 source inventory schema differs")
    observed = canonical_digest(record, "inventory_sha256")
    if record.get("inventory_sha256") != observed:
        raise ValueError("Task 470 source inventory digest differs")
    return record


@dataclass(frozen=True)
class Candidate:
    index: int
    episode_index: int
    episode_length: int
    episode_offset: int
    history_start_step: int
    history_end_step: int
    source_future_start_step: int
    source_future_end_step: int
    reference_goal_step: int
    source_crossing_step: int
    source_crossing_y: float
    start_side: int
    goal_side: int
    final_goal_distance: float

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Candidate":
        return cls(**{field: value[field] for field in cls.__dataclass_fields__})

    def as_dict(self) -> dict[str, Any]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}

    @property
    def source_future_frames(self) -> int:
        return self.source_future_end_step - self.source_future_start_step + 1

    @property
    def source_id(self) -> str:
        return (
            f"episode-{self.episode_index:06d}/"
            f"history-{self.history_start_step:03d}-{self.history_end_step:03d}/"
            f"source-future-{self.source_future_start_step:03d}-"
            f"{self.source_future_end_step:03d}"
        )

    def validate(self) -> None:
        if self.index != self.episode_index or self.index < 0:
            raise ValueError("candidate index must preserve raw episode identity")
        if self.history_end_step - self.history_start_step + 1 != HISTORY_FRAMES:
            raise ValueError("candidate history length differs")
        if self.source_future_start_step != self.history_end_step + 1:
            raise ValueError("candidate history and source future are not contiguous")
        if self.reference_goal_step != self.source_future_end_step:
            raise ValueError("candidate Reference goal must be the source terminal frame")
        if self.source_future_end_step != self.episode_length - 1:
            raise ValueError("candidate source future must end at the terminal frame")
        if not 1 <= self.source_future_frames <= MAX_SOURCE_FUTURE_FRAMES:
            raise ValueError("candidate source future frame count differs")
        if not (
            self.source_future_start_step
            <= self.source_crossing_step
            <= self.source_future_end_step
        ):
            raise ValueError("candidate source future does not contain the room crossing")
        if not DOOR_MIN_Y <= self.source_crossing_y <= DOOR_MAX_Y:
            raise ValueError("candidate source crossing is outside the released doorway")
        if self.start_side not in {-1, 1} or self.goal_side != -self.start_side:
            raise ValueError("candidate start and goal must be in opposite rooms")
        if not 0.0 <= self.final_goal_distance < SUCCESS_DISTANCE_EXCLUSIVE:
            raise ValueError("candidate final state is not a successful achieved goal")


@dataclass(frozen=True)
class CandidateInventory:
    digest: str
    source_inventory_sha256: str
    source_hdf5_sha256: str
    complete: bool
    full_generation_eligible: bool
    candidates: tuple[Candidate, ...]
    excluded_episodes: tuple[dict[str, Any], ...]


SUPPORTED_EXCLUSIONS = {
    "insufficient-history",
    "same-room-goal",
    "target-drift",
    "unsuccessful-final-state",
    "no-room-crossing",
    "invalid-doorway-crossing",
    "crossing-before-retained-source-future",
}


def load_candidate_inventory(path: Path, *, purpose: str) -> CandidateInventory:
    record = _read_json(path)
    if record.get("schema_version") != CANDIDATE_INVENTORY_SCHEMA:
        raise ValueError("Task 470 candidate inventory schema differs")
    observed = canonical_digest(record, "inventory_sha256")
    if record.get("inventory_sha256") != observed:
        raise ValueError("Task 470 candidate inventory digest differs")
    if record.get("selection_policy") != SELECTION_POLICY:
        raise ValueError("Task 470 candidate selection policy differs")
    hdf5_sha256 = record.get("source_hdf5_sha256")
    if not isinstance(hdf5_sha256, str) or not hdf5_sha256:
        raise ValueError("Task 470 candidate HDF5 identity is absent")
    if purpose == "full" and hdf5_sha256 != SOURCE_HDF5_SHA256:
        raise ValueError("Full candidate HDF5 SHA-256 differs")
    if record.get("parameters") != {
        "history_frames": HISTORY_FRAMES,
        "maximum_source_future_frames": MAX_SOURCE_FUTURE_FRAMES,
        "success_distance_exclusive": SUCCESS_DISTANCE_EXCLUSIVE,
        "source_doorway_y_inclusive": [DOOR_MIN_Y, DOOR_MAX_Y],
        "canonical_route_policy": ROUTE_POLICY,
        "canonical_route_speed_pixels_per_frame": CANONICAL_ROUTE_SPEED,
        "canonical_doorway_center": [WALL_CENTER_X, DOOR_CENTER_Y],
        "maximum_target_frames": MAX_TARGET_FRAMES,
    }:
        raise ValueError("Task 470 candidate inventory parameters differ")
    if purpose == "full" and not record.get("full_generation_eligible"):
        raise ValueError("candidate inventory is not eligible for Full")

    candidates = tuple(Candidate.from_dict(item) for item in record["candidates"])
    for candidate in candidates:
        candidate.validate()
    candidate_indices = [item.index for item in candidates]
    if candidate_indices != sorted(candidate_indices) or len(candidate_indices) != len(
        set(candidate_indices)
    ):
        raise ValueError("candidate indices must be sorted and unique")
    if int(record.get("candidate_count", -1)) != len(candidates):
        raise ValueError("candidate inventory count differs")

    exclusions = tuple(record.get("excluded_episodes", []))
    if int(record.get("excluded_episode_count", -1)) != len(exclusions):
        raise ValueError("candidate exclusion count differs")
    excluded_indices = [int(item["episode_index"]) for item in exclusions]
    if (
        excluded_indices != sorted(excluded_indices)
        or len(excluded_indices) != len(set(excluded_indices))
        or set(excluded_indices).intersection(candidate_indices)
    ):
        raise ValueError("excluded episodes must be sorted, unique, and disjoint")
    if any(item.get("reason") not in SUPPORTED_EXCLUSIONS for item in exclusions):
        raise ValueError("candidate inventory has an unsupported exclusion reason")
    if record.get("complete") and sorted(candidate_indices + excluded_indices) != list(
        range(EXPECTED_EPISODES)
    ):
        raise ValueError("complete inventory does not account for every episode")
    if record.get("complete") and (
        len(candidates) != EXPECTED_CANDIDATES or hdf5_sha256 != SOURCE_HDF5_SHA256
    ):
        raise ValueError("complete Task 470 candidate census differs")

    return CandidateInventory(
        digest=observed,
        source_inventory_sha256=str(record["source_inventory_sha256"]),
        source_hdf5_sha256=hdf5_sha256,
        complete=bool(record.get("complete")),
        full_generation_eligible=bool(record.get("full_generation_eligible")),
        candidates=candidates,
        excluded_episodes=exclusions,
    )


def write_candidate_inventory(path: Path, record: dict[str, Any]) -> str:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite inventory: {path}")
    record = dict(record)
    digest = canonical_digest(record, "inventory_sha256")
    record["inventory_sha256"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with path.open("xb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
                zipped.write(
                    (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode(
                        "utf-8"
                    )
                )
    else:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    return digest


__all__ = [
    "Candidate",
    "CandidateInventory",
    "canonical_digest",
    "load_candidate_inventory",
    "load_source_inventory",
    "write_candidate_inventory",
]
