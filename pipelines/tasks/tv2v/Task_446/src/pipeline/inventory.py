"""Validate a runtime-produced Task 446 source inventory."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from .config import (EXPECTED_ELIGIBLE_SAMPLES, INVENTORY_SCHEMA, RAW_PREFIX, SOURCE_REVISION,
                     TASK_ID, TASK_NAME, canonical_sample_id)
from .semantics import classify_instruction_list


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
        row = cls(str(value["path"]), int(value.get("bytes", value.get("size"))), str(value["crc32"]),
                  int(value["compression"]), int(value["header_offset"]))
        path = PurePosixPath(row.path)
        if path.is_absolute() or ".." in path.parts or row.size <= 0 or row.compression != 0:
            raise ValueError(f"invalid ZIP member identity: {row.path}")
        return row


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
        archive, members = value["archive"], value["members"]
        row = cls(
            int(value["ordinal"]), str(value["source_sample_id"]), int(value["shard"]),
            str(archive["key"]), str(archive["version_id"]), str(archive["etag"]),
            int(archive["bytes"]), str(archive["sha256"]),
            Member.from_dict(members["prompt"]), Member.from_dict(members["input"]),
            Member.from_dict(members["target"]), tuple(value["instructions"]),
            str(value["selected_instruction"]), tuple(value.get("semantic_tags", ())),
        )
        if len(row.source_sample_id) != 32 or any(c not in "0123456789abcdef" for c in row.source_sample_id):
            raise ValueError("publisher sample ID must be lowercase 32-character hex")
        if (not row.instructions or any(not isinstance(item, str) or not item.strip() for item in row.instructions)
                or row.selected_instruction != row.instructions[0]):
            raise ValueError("selected instruction must be the first exact publisher instruction")
        eligible, _, tags = classify_instruction_list(list(row.instructions))
        if not eligible or tags != row.semantic_tags:
            raise ValueError("candidate no longer satisfies Task 446 semantics")
        if (row.archive_key != f"{RAW_PREFIX}{row.shard}.zip" or not row.archive_version_id
                or len(row.archive_sha256) != 64):
            raise ValueError("candidate archive identity differs from the Task source corridor")
        return row


def _identity(candidates: list[Candidate]) -> list[dict[str, Any]]:
    return [{
        "source_sample_id": row.source_sample_id,
        "shard": row.shard,
        "archive_version_id": row.archive_version_id,
        "members": {kind: {
            "path": member.path, "size": member.size, "crc32": member.crc32,
            "compression": member.compression, "header_offset": member.header_offset,
        } for kind, member in (("prompt", row.prompt_member), ("input", row.input_member), ("target", row.target_member))},
        "instructions": list(row.instructions),
        "semantic_tags": list(row.semantic_tags),
    } for row in candidates]


def load_inventory(path: Path, *, require_complete: bool) -> tuple[dict[str, Any], list[Candidate]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if require_complete and manifest.get("schema_version") != INVENTORY_SCHEMA:
        raise ValueError("formal generation requires a runtime-produced inventory")
    if manifest.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("inventory Task identity differs")
    if manifest.get("source", {}).get("revision") != SOURCE_REVISION:
        raise ValueError("inventory source revision differs")
    candidates = [Candidate.from_dict(row) for row in manifest.get("candidates", [])]
    if manifest.get("eligible_count") != len(candidates):
        raise ValueError("inventory candidate count differs")
    if [row.ordinal for row in candidates] != list(range(len(candidates))):
        raise ValueError("candidate ordinals must be continuous")
    if len({row.source_sample_id for row in candidates}) != len(candidates):
        raise ValueError("publisher sample IDs must be unique")
    if digest(_identity(candidates)) != manifest.get("candidate_identity_sha256"):
        raise ValueError("candidate identity digest differs")
    if require_complete and len(candidates) != EXPECTED_ELIGIBLE_SAMPLES:
        raise ValueError(f"formal inventory must contain {EXPECTED_ELIGIBLE_SAMPLES} candidates")
    return manifest, candidates


def select_candidates(candidates: list[Candidate], *, num_samples: int | None,
                      sample_indices: Iterable[int] | None) -> list[Candidate]:
    if num_samples is not None and sample_indices is not None:
        raise ValueError("num_samples and sample_indices are mutually exclusive")
    if num_samples is not None:
        if num_samples <= 0 or num_samples > len(candidates):
            raise ValueError("num_samples outside inventory")
        return candidates[:num_samples]
    if sample_indices is not None:
        indices = list(sample_indices)
        if not indices or len(indices) != len(set(indices)) or min(indices) < 0 or max(indices) >= len(candidates):
            raise ValueError("sample_indices must be unique valid zero-based ordinals")
        return [candidates[index] for index in sorted(indices)]
    return candidates
