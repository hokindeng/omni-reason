"""Frozen source-inventory and deterministic candidate handling."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import EXPECTED_GROUPS, EXPECTED_PAIRED_FRAMES, EXPECTED_SAMPLES, WINDOW_FRAMES, canonical_sample_id

INVENTORY_SCHEMA = "task585-laia-weather-pair-inventory/1"


@dataclass(frozen=True)
class ObjectIdentity:
    bucket: str
    key: str
    version_id: str
    size: int
    etag: str
    sha256: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ObjectIdentity":
        result = cls(
            bucket=str(value["bucket"]), key=str(value["key"]),
            version_id=str(value["version_id"]), size=int(value["size"]),
            etag=str(value["etag"]), sha256=str(value["sha256"]),
        )
        if len(result.sha256) != 64 or not result.version_id:
            raise ValueError("source object identity is incomplete")
        return result


@dataclass(frozen=True)
class Group:
    source_id: str
    frame_count: int
    first_ordinal: int
    clear: ObjectIdentity
    rain: ObjectIdentity

    @property
    def window_count(self) -> int:
        return self.frame_count // WINDOW_FRAMES


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    group: Group
    frame_start: int

    @property
    def sample_id(self) -> str:
        return canonical_sample_id(self.ordinal)


def _canonical_digest(groups: list[dict[str, Any]]) -> str:
    payload = json.dumps(groups, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_inventory(path: Path) -> tuple[dict[str, Any], list[Group], list[Candidate]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != INVENTORY_SCHEMA:
        raise ValueError("unsupported source inventory schema")
    if payload.get("groups_sha256") != _canonical_digest(payload.get("groups", [])):
        raise ValueError("source inventory group digest differs")
    groups: list[Group] = []
    candidates: list[Candidate] = []
    previous_end = -1
    for row in payload["groups"]:
        group = Group(
            source_id=str(row["source_id"]), frame_count=int(row["frame_count"]),
            first_ordinal=int(row["first_ordinal"]),
            clear=ObjectIdentity.from_dict(row["clear"]),
            rain=ObjectIdentity.from_dict(row["rain"]),
        )
        if group.first_ordinal <= previous_end:
            raise ValueError("inventory group ordinal ranges overlap or are unordered")
        groups.append(group)
        for local in range(group.window_count):
            candidates.append(Candidate(group.first_ordinal + local, group, local * WINDOW_FRAMES))
        previous_end = group.first_ordinal + group.window_count - 1
    scope = payload.get("scope")
    if scope not in {"gate-b-validation", "full"}:
        raise ValueError("source inventory scope is invalid")
    if payload.get("expected_full_groups") != EXPECTED_GROUPS:
        raise ValueError("expected full group count differs")
    if payload.get("expected_full_frames") != EXPECTED_PAIRED_FRAMES:
        raise ValueError("expected full frame count differs")
    if payload.get("expected_full_samples") != EXPECTED_SAMPLES:
        raise ValueError("expected full sample count differs")
    if scope == "full" and (
        len(groups) != EXPECTED_GROUPS
        or sum(group.frame_count for group in groups) != EXPECTED_PAIRED_FRAMES
        or len(candidates) != EXPECTED_SAMPLES
    ):
        raise ValueError("full source inventory population differs")
    return payload, groups, candidates


def select_candidates(
    candidates: list[Candidate], *, num_samples: int | None, sample_indices: tuple[int, ...] | None
) -> list[Candidate]:
    if num_samples is not None:
        if not 0 <= num_samples <= len(candidates):
            raise ValueError("num_samples outside candidate range")
        return candidates[:num_samples]
    if sample_indices is not None:
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError("sample indices must be unique")
        by_ordinal = {candidate.ordinal: candidate for candidate in candidates}
        try:
            return [by_ordinal[index] for index in sample_indices]
        except KeyError as error:
            raise ValueError(f"sample ordinal absent from this inventory: {error.args[0]}") from error
    return list(candidates)
