"""Content-addressed source and candidate inventories for Task 453."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    CANDIDATE_INVENTORY_SCHEMA,
    EXPECTED_EPISODES,
    FUTURE_FRAMES,
    HISTORY_FRAMES,
    MIN_BLOCK_POSE_CHANGE_SCORE,
    SELECTION_POLICY,
    SOURCE_INVENTORY_SCHEMA,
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
        raise ValueError("Task 453 source inventory schema differs")
    observed = canonical_digest(record, "inventory_sha256")
    if record.get("inventory_sha256") != observed:
        raise ValueError("Task 453 source inventory digest differs")
    return record


@dataclass(frozen=True)
class Candidate:
    index: int
    episode_index: int
    episode_length: int
    episode_offset: int
    history_start_step: int
    history_end_step: int
    target_start_step: int
    target_end_step: int
    goal_step: int
    block_translation_pixels: float
    block_angle_radians: float
    pose_change_score: float

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Candidate":
        return cls(**{field: value[field] for field in cls.__dataclass_fields__})

    def as_dict(self) -> dict[str, Any]:
        return {
            field: getattr(self, field) for field in self.__dataclass_fields__
        }

    @property
    def source_id(self) -> str:
        return (
            f"episode-{self.episode_index:06d}/"
            f"history-{self.history_start_step:03d}-{self.history_end_step:03d}/"
            f"future-{self.target_start_step:03d}-{self.target_end_step:03d}"
        )


@dataclass(frozen=True)
class CandidateInventory:
    digest: str
    source_inventory_sha256: str
    source_hdf5_sha256: str
    complete: bool
    full_generation_eligible: bool
    candidates: tuple[Candidate, ...]
    excluded_episodes: tuple[dict[str, Any], ...]


def load_candidate_inventory(path: Path, *, purpose: str) -> CandidateInventory:
    record = _read_json(path)
    if record.get("schema_version") != CANDIDATE_INVENTORY_SCHEMA:
        raise ValueError("Task 453 candidate inventory schema differs")
    observed = canonical_digest(record, "inventory_sha256")
    if record.get("inventory_sha256") != observed:
        raise ValueError("Task 453 candidate inventory digest differs")
    if record.get("selection_policy") != SELECTION_POLICY:
        raise ValueError("Task 453 candidate selection policy differs")
    hdf5_sha256 = record.get("source_hdf5_sha256")
    if not isinstance(hdf5_sha256, str) or not hdf5_sha256:
        raise ValueError("Task 453 candidate HDF5 identity is absent")
    if purpose == "full" and (
        len(hdf5_sha256) != 64
        or any(character not in "0123456789abcdef" for character in hdf5_sha256)
    ):
        raise ValueError("Full candidate HDF5 SHA-256 is invalid")
    parameters = record.get("parameters")
    if parameters != {
        "history_frames": HISTORY_FRAMES,
        "future_frames": FUTURE_FRAMES,
        "minimum_block_pose_change_score_exclusive": (
            MIN_BLOCK_POSE_CHANGE_SCORE
        ),
    }:
        raise ValueError("Task 453 candidate inventory parameters differ")
    if purpose == "full" and not record.get("full_generation_eligible"):
        raise ValueError("candidate inventory is not eligible for Full")
    candidates = tuple(Candidate.from_dict(item) for item in record["candidates"])
    candidate_indices = [item.index for item in candidates]
    if (
        candidate_indices != sorted(candidate_indices)
        or len(candidate_indices) != len(set(candidate_indices))
        or any(index < 0 for index in candidate_indices)
    ):
        raise ValueError("candidate indices must be sorted, unique, and non-negative")
    episode_indices = [item.episode_index for item in candidates]
    if episode_indices != sorted(episode_indices) or len(episode_indices) != len(
        set(episode_indices)
    ):
        raise ValueError("candidate episodes must be sorted and unique")
    if candidate_indices != episode_indices:
        raise ValueError("candidate indices must preserve raw episode identity")
    if int(record.get("candidate_count", -1)) != len(candidates):
        raise ValueError("candidate inventory count differs")
    if record.get("complete") and any(
        item.pose_change_score <= MIN_BLOCK_POSE_CHANGE_SCORE
        for item in candidates
    ):
        raise ValueError("complete inventory contains an ineligible candidate")
    exclusions = tuple(record.get("excluded_episodes", []))
    if int(record.get("excluded_episode_count", -1)) != len(exclusions):
        raise ValueError("candidate exclusion count differs")
    excluded_episode_indices = [int(item["episode_index"]) for item in exclusions]
    if (
        excluded_episode_indices != sorted(excluded_episode_indices)
        or len(excluded_episode_indices) != len(set(excluded_episode_indices))
        or set(excluded_episode_indices).intersection(episode_indices)
    ):
        raise ValueError("excluded candidate episodes must be sorted, unique, and disjoint")
    if record.get("complete") and any(
        item.get("reason") != "insufficient-max-block-pose-change"
        for item in exclusions
    ):
        raise ValueError("complete inventory has an unsupported exclusion reason")
    if record.get("complete") and any(
        float(item.get("max_pose_change_score", float("inf")))
        > MIN_BLOCK_POSE_CHANGE_SCORE
        for item in exclusions
    ):
        raise ValueError("complete inventory excludes an eligible candidate")
    if record.get("complete") and sorted(
        episode_indices + excluded_episode_indices
    ) != list(range(EXPECTED_EPISODES)):
        raise ValueError("complete inventory does not account for every episode")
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
