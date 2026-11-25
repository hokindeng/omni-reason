"""Load and validate the immutable RefVideo-6M Task 444 source inventory."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    DIRECTION_PARSER,
    EXCLUDED_SOURCE_INPUTS,
    EXPECTED_ARCHIVES,
    EXPECTED_ZIP_BYTES,
    GATE_B_ARCHIVE_END,
    GATE_B_ARCHIVE_START,
    GATE_B_ARCHIVES,
    INVENTORY_BUILDER,
    INVENTORY_SCHEMA,
    INVENTORY_SCOPE_FULL,
    INVENTORY_SCOPE_GATE_B,
    INVENTORY_SCOPE_LOCAL,
    PROMPT_POLICY,
    RAW_PREFIX,
    SOURCE_EXCLUSION_POLICY,
    SOURCE_REVISION,
)
from .direction import Direction, normalize_instruction


def canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Archive:
    key: str
    version_id: str
    etag: str
    size: int


@dataclass(frozen=True)
class Member:
    name: str
    header_offset: int
    size: int
    crc32: int


@dataclass(frozen=True)
class Candidate:
    index: int
    source_id: str
    archive: Archive
    prompt_member: Member
    input_member: Member
    target_member: Member
    reference_member: Member
    reference_sha256: str
    raw_instruction: str
    prompt: str
    direction: dict[str, Any]

    @property
    def source_uri(self) -> str:
        return (
            f"s3://__OMNI_TV2V_BUCKET__/{self.archive.key}?versionId={self.archive.version_id}"
            f"#member={self.prompt_member.name}"
        )


@dataclass(frozen=True)
class SourceInventory:
    raw: dict[str, Any]
    archives: tuple[Archive, ...]
    candidates: tuple[Candidate, ...]
    excluded_candidates: tuple[Candidate, ...]

    @property
    def digest(self) -> str:
        return str(self.raw["inventory_digest"])

    @property
    def complete(self) -> bool:
        return bool(self.raw["complete"])

    @property
    def scope(self) -> str:
        return str(self.raw["inventory_scope"])

    @property
    def source_candidate_count(self) -> int:
        return len(self.candidates) + len(self.excluded_candidates)

    @property
    def exclusion_records(self) -> tuple[dict[str, Any], ...]:
        return tuple(source_exclusion_record(item) for item in self.excluded_candidates)


def source_exclusion_identity(member: Member) -> dict[str, Any] | None:
    """Return the frozen Owner exclusion matched by a source Input member."""

    for identity in EXCLUDED_SOURCE_INPUTS:
        if (
            member.size == identity["input_size"]
            and member.crc32 == identity["input_crc32"]
        ):
            return identity
    return None


def source_exclusion_record(candidate: Candidate) -> dict[str, Any]:
    identity = source_exclusion_identity(candidate.input_member)
    if identity is None:
        raise ValueError("candidate does not match a Task 444 source exclusion")
    return {
        "policy": SOURCE_EXCLUSION_POLICY,
        "reason": identity["reason"],
        "owner_decision_date": identity["owner_decision_date"],
        "candidate_index": candidate.index,
        "source_id": candidate.source_id,
        "input_member": candidate.input_member.name,
        "input_size": candidate.input_member.size,
        "input_crc32": candidate.input_member.crc32,
        "input_sha256": identity["input_sha256"],
    }


def _member(value: Any) -> Member:
    if not isinstance(value, dict) or set(value) != {
        "name",
        "header_offset",
        "size",
        "crc32",
    }:
        raise ValueError("invalid Task 444 ZIP member record")
    member = Member(
        name=value["name"],
        header_offset=int(value["header_offset"]),
        size=int(value["size"]),
        crc32=int(value["crc32"]),
    )
    if (
        not member.name
        or member.header_offset < 0
        or member.size <= 0
        or not 0 <= member.crc32 <= 0xFFFFFFFF
    ):
        raise ValueError("invalid Task 444 ZIP member values")
    return member


def load_inventory(path: Path, *, purpose: str) -> SourceInventory:
    if purpose not in {"local", "validation", "full"}:
        raise ValueError(
            "Task 444 inventory purpose must be local, validation, or full"
        )
    value = json.loads(gzip.decompress(path.read_bytes()))
    if value.get("schema_version") != INVENTORY_SCHEMA:
        raise ValueError("unsupported Task 444 source inventory")
    if value.get("inventory_builder") != INVENTORY_BUILDER:
        raise ValueError("Task 444 inventory builder differs")
    unsigned = dict(value)
    observed_digest = unsigned.pop("inventory_digest", None)
    if observed_digest != canonical_digest(unsigned):
        raise ValueError("Task 444 source inventory digest mismatch")
    if value.get("source_revision") != SOURCE_REVISION:
        raise ValueError("Task 444 source revision differs")
    if value.get("raw_prefix") != RAW_PREFIX:
        raise ValueError("Task 444 Raw prefix differs")
    if value.get("prompt_policy") != PROMPT_POLICY:
        raise ValueError("Task 444 Prompt policy differs")
    if value.get("direction_parser") != DIRECTION_PARSER:
        raise ValueError("Task 444 direction parser differs")
    scope = value.get("inventory_scope")
    if scope not in {
        INVENTORY_SCOPE_LOCAL,
        INVENTORY_SCOPE_GATE_B,
        INVENTORY_SCOPE_FULL,
    }:
        raise ValueError("Task 444 source inventory scope is invalid")
    if purpose == "validation" and scope not in {
        INVENTORY_SCOPE_GATE_B,
        INVENTORY_SCOPE_FULL,
    }:
        raise ValueError("Validation requires a sealed Gate B or Full inventory")
    if purpose == "full" and (
        scope != INVENTORY_SCOPE_FULL
        or value.get("complete") is not True
        or value.get("full_generation_eligible") is not True
    ):
        raise ValueError("Full requires the complete Full-eligible Task 444 inventory")

    archives = tuple(
        Archive(
            key=item["key"],
            version_id=item["version_id"],
            etag=item["etag"],
            size=int(item["size"]),
        )
        for item in value["archives"]
    )
    archive_by_key = {item.key: item for item in archives}
    if len(archive_by_key) != len(archives) or any(
        not item.key.startswith(RAW_PREFIX)
        or not item.key.endswith(".zip")
        or not item.version_id
        or not item.etag
        or item.size <= 0
        for item in archives
    ):
        raise ValueError("invalid Task 444 archive roster")
    if value.get("complete") is True and (
        len(archives) != EXPECTED_ARCHIVES
        or sum(item.size for item in archives) != EXPECTED_ZIP_BYTES
    ):
        raise ValueError("complete Task 444 archive census differs")
    if scope == INVENTORY_SCOPE_FULL and (
        value.get("complete") is not True
        or value.get("full_generation_eligible") is not True
    ):
        raise ValueError("Task 444 Full inventory flags differ")
    if scope == INVENTORY_SCOPE_GATE_B:
        source_scope = value.get("source_scope", {})
        expected_indices = list(range(GATE_B_ARCHIVE_START, GATE_B_ARCHIVE_END + 1))
        observed_indices = [int(Path(item.key).stem) for item in archives]
        if (
            value.get("complete") is not False
            or value.get("full_generation_eligible") is not False
            or len(archives) != GATE_B_ARCHIVES
            or observed_indices != expected_indices
            or source_scope.get("purpose") != "gate-b-validation-only"
            or source_scope.get("archive_indices") != expected_indices
        ):
            raise ValueError("Task 444 Gate B inventory scope differs")

    candidates = []
    source_ids = set()
    for expected_index, row in enumerate(value["candidates"]):
        if row.get("index") != expected_index:
            raise ValueError("Task 444 candidate indices must be contiguous")
        source_id = row.get("source_id")
        if not isinstance(source_id, str) or not source_id or source_id in source_ids:
            raise ValueError("Task 444 source IDs must be unique non-empty strings")
        source_ids.add(source_id)
        archive = archive_by_key.get(row.get("archive_key"))
        if archive is None:
            raise ValueError("Task 444 candidate references an unknown archive")
        direction = row.get("direction")
        if not isinstance(direction, dict):
            raise TypeError("Task 444 candidate direction is invalid")
        try:
            parsed_direction = Direction(
                angle_degrees=float(direction["angle_degrees"]),
                descriptor=str(direction["descriptor"]),
                width=int(direction["reference_width"]),
                height=int(direction["reference_height"]),
                analysis_width=int(direction["analysis_width"]),
                analysis_height=int(direction["analysis_height"]),
                foreground_pixels=int(direction["foreground_pixels"]),
                foreground_fraction=float(direction["foreground_fraction"]),
                axis_anisotropy=float(direction["axis_anisotropy"]),
                centroid_axis_offset=float(direction["centroid_axis_offset"]),
                parser=str(direction["parser"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Task 444 candidate direction facts are invalid"
            ) from error
        if direction != parsed_direction.as_dict() or not (
            parsed_direction.parser == DIRECTION_PARSER
            and 0.0 <= parsed_direction.angle_degrees < 360.0
            and min(parsed_direction.width, parsed_direction.height) >= 128
            and max(parsed_direction.width, parsed_direction.height) <= 4096
            and 0 < parsed_direction.analysis_width <= 320
            and 0 < parsed_direction.analysis_height <= 320
            and parsed_direction.foreground_pixels >= 40
            and 0.0002 <= parsed_direction.foreground_fraction <= 0.08
            and parsed_direction.axis_anisotropy >= 2.0
            and parsed_direction.centroid_axis_offset >= 0.025
        ):
            raise ValueError("Task 444 candidate direction identity differs")
        raw_instruction = row.get("raw_instruction")
        prompt = row.get("prompt")
        if not isinstance(raw_instruction, str) or not isinstance(prompt, str):
            raise TypeError("Task 444 candidate Prompt record is incomplete")
        if prompt != normalize_instruction(raw_instruction, parsed_direction):
            raise ValueError("Task 444 candidate Prompt conversion differs")
        expected_members = {
            "prompt_member": f"{source_id}_prompt.txt",
            "reference_member": f"{source_id}_img_ref.jpeg",
            "input_member": f"{source_id}_src_video.mp4",
            "target_member": f"{source_id}_tgt_video.mp4",
        }
        if any(
            row.get(field, {}).get("name") != name
            for field, name in expected_members.items()
        ):
            raise ValueError("Task 444 candidate member pairing differs")
        reference_sha256 = row.get("reference_sha256")
        if (
            not isinstance(reference_sha256, str)
            or len(reference_sha256) != 64
            or any(
                character not in "0123456789abcdef" for character in reference_sha256
            )
        ):
            raise ValueError("Task 444 candidate reference SHA-256 is invalid")
        candidates.append(
            Candidate(
                index=expected_index,
                source_id=source_id,
                archive=archive,
                prompt_member=_member(row["prompt_member"]),
                input_member=_member(row["input_member"]),
                target_member=_member(row["target_member"]),
                reference_member=_member(row["reference_member"]),
                reference_sha256=reference_sha256,
                raw_instruction=raw_instruction,
                prompt=prompt,
                direction=direction,
            )
        )
    if not candidates:
        raise ValueError("Task 444 source inventory has no eligible candidates")
    if value.get("stats", {}).get("eligible_candidates") != len(candidates):
        raise ValueError("Task 444 inventory candidate count differs")
    excluded_candidates = tuple(
        item for item in candidates if source_exclusion_identity(item.input_member)
    )
    eligible_candidates = tuple(
        item for item in candidates if source_exclusion_identity(item.input_member) is None
    )
    matched_identities = {
        (item.input_member.size, item.input_member.crc32)
        for item in excluded_candidates
    }
    expected_identities = {
        (int(item["input_size"]), int(item["input_crc32"]))
        for item in EXCLUDED_SOURCE_INPUTS
    }
    if purpose in {"validation", "full"} and matched_identities != expected_identities:
        raise ValueError("Task 444 Owner source exclusions do not resolve exactly")
    if not eligible_candidates:
        raise ValueError("Task 444 source exclusions removed every candidate")
    return SourceInventory(
        raw=value,
        archives=archives,
        candidates=eligible_candidates,
        excluded_candidates=excluded_candidates,
    )


__all__ = [
    "Archive",
    "Candidate",
    "Member",
    "SourceInventory",
    "canonical_digest",
    "load_inventory",
    "source_exclusion_identity",
    "source_exclusion_record",
]
