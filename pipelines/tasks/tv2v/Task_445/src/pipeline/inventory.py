"""Load and validate the frozen Task 445 source inventory."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from .config import (
    EXPECTED_SOURCE_ARCHIVES,
    EXPECTED_ELIGIBLE_SAMPLES,
    EXPECTED_WEATHER_FAMILY_RECORDS,
    INVENTORY_SCHEMA,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
    canonical_sample_id,
)


def canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


@dataclass(frozen=True)
class Member:
    path: str
    size: int
    crc32: str
    compression: int
    header_offset: int

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Member":
        member = cls(
            path=str(value["path"]),
            size=int(value["bytes"]),
            crc32=str(value["crc32"]),
            compression=int(value["compression"]),
            header_offset=int(value["header_offset"]),
        )
        path = PurePosixPath(member.path)
        if path.is_absolute() or ".." in path.parts or member.size <= 0:
            raise ValueError(f"invalid member identity: {member.path}")
        if member.compression != 0:
            raise ValueError(f"Task 445 requires ZIP_STORED members: {member.path}")
        return member


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    source_sample_id: str
    shard: int
    archive_key: str
    archive_version_id: str
    archive_etag: str
    archive_size: int
    archive_sha256: str
    prompt_member: Member
    input_member: Member
    target_member: Member
    instructions: tuple[str, ...]
    selected_instruction: str
    semantic_tags: tuple[str, ...]

    @property
    def sample_id(self) -> str:
        return canonical_sample_id(self.ordinal)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Candidate":
        archive = value["archive"]
        members = value["members"]
        candidate = cls(
            ordinal=int(value["ordinal"]),
            source_sample_id=str(value["source_sample_id"]),
            shard=int(value["shard"]),
            archive_key=str(archive["key"]),
            archive_version_id=str(archive["version_id"]),
            archive_etag=str(archive["etag"]),
            archive_size=int(archive["bytes"]),
            archive_sha256=str(archive["sha256"]),
            prompt_member=Member.from_dict(members["prompt"]),
            input_member=Member.from_dict(members["input"]),
            target_member=Member.from_dict(members["target"]),
            instructions=tuple(value["instructions"]),
            selected_instruction=str(value["selected_instruction"]),
            semantic_tags=tuple(value["semantic_tags"]),
        )
        if len(candidate.source_sample_id) != 32 or any(c not in "0123456789abcdef" for c in candidate.source_sample_id):
            raise ValueError("publisher sample ID must be 32-character lowercase hex")
        if not candidate.instructions or candidate.selected_instruction != candidate.instructions[0]:
            raise ValueError("selected instruction must be the first publisher instruction")
        if not candidate.semantic_tags:
            raise ValueError("eligible candidate must have semantic tags")
        return candidate


def load_inventory(path: Path) -> tuple[dict[str, Any], list[Candidate]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != INVENTORY_SCHEMA:
        raise ValueError("source inventory schema differs")
    source = manifest.get("source", {})
    if source.get("revision") != SOURCE_REVISION:
        raise ValueError("source revision differs")
    if source.get("archive_count") != EXPECTED_SOURCE_ARCHIVES:
        raise ValueError("source archive count differs")
    if manifest.get("weather_family_count") != EXPECTED_WEATHER_FAMILY_RECORDS:
        raise ValueError("weather-family count differs")
    candidates = [Candidate.from_dict(row) for row in manifest.get("candidates", [])]
    if manifest.get("eligible_count") != len(candidates):
        raise ValueError("eligible candidate count differs")
    if len(candidates) != EXPECTED_ELIGIBLE_SAMPLES:
        raise ValueError("eligible candidate count differs from the frozen contract")
    if [row.ordinal for row in candidates] != list(range(len(candidates))):
        raise ValueError("candidate ordinals are not continuous")
    if len({row.source_sample_id for row in candidates}) != len(candidates):
        raise ValueError("publisher sample IDs are not unique")
    identity = [
        {
            "source_sample_id": row.source_sample_id,
            "shard": row.shard,
            "archive_version_id": row.archive_version_id,
            "members": {
                "prompt": row.prompt_member.__dict__,
                "input": row.input_member.__dict__,
                "target": row.target_member.__dict__,
            },
            "instructions": list(row.instructions),
            "semantic_tags": list(row.semantic_tags),
        }
        for row in candidates
    ]
    if digest(identity) != manifest.get("candidate_identity_sha256"):
        raise ValueError("candidate identity digest differs")
    if manifest.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("inventory Task identity differs")
    return manifest, candidates


def select_candidates(
    candidates: list[Candidate], *, num_samples: int | None, sample_indices: Iterable[int] | None
) -> list[Candidate]:
    if num_samples is not None and sample_indices is not None:
        raise ValueError("num_samples and sample_indices are mutually exclusive")
    if num_samples is not None:
        if num_samples <= 0 or num_samples > len(candidates):
            raise ValueError("num_samples outside eligible census")
        return candidates[:num_samples]
    if sample_indices is not None:
        indices = list(sample_indices)
        if not indices or len(indices) != len(set(indices)) or min(indices) < 0 or max(indices) >= len(candidates):
            raise ValueError("sample_indices must be unique eligible zero-based ordinals")
        return [candidates[index] for index in sorted(indices)]
    return candidates
