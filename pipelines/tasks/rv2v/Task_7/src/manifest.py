"""Frozen audit, leakage split, and generation-manifest logic for Task 7."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.census import digest
from src.config import (
    ACCEPTED_IDENTITY_SHA256,
    COMPLETE_AUDIT_FILE_SHA256,
    EXPECTED_FULL_UNITS,
    FULL_MANIFEST_SCHEMA,
    PRE_GENERATION_EXCLUSION_COUNT,
    RAW_BUCKET,
    REVISION,
    SELECTION_SCHEMA,
    SOURCE_INVENTORY_SHA256,
    STRUCTURAL_CANDIDATE_COUNT,
    TASK_ID,
    TASK_NAME,
    VALIDATION_SAMPLE_COUNT,
    canonical_sample_id,
)


def sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load_complete_audit(path: Path) -> dict[str, Any]:
    if sha256_file(path) != COMPLETE_AUDIT_FILE_SHA256:
        raise ValueError("complete audit file SHA-256 differs from the frozen audit")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        audit = json.load(handle)
    expected = {
        "source_revision": REVISION,
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "accepted_count": EXPECTED_FULL_UNITS,
        "accepted_identity_sha256": ACCEPTED_IDENTITY_SHA256,
        "structural_candidates": STRUCTURAL_CANDIDATE_COUNT,
        "excluded_count": 4,
        "alignment_pass_count": EXPECTED_FULL_UNITS,
    }
    for field, value in expected.items():
        if audit.get(field) != value:
            raise ValueError(f"complete audit {field} differs from frozen policy")
    rows = audit.get("candidate_records")
    if not isinstance(rows, list) or len(rows) != EXPECTED_FULL_UNITS:
        raise ValueError("complete audit candidate roster is incomplete")
    observed_order = [(int(row["shard"]), row["source_sample_id"]) for row in rows]
    if observed_order != sorted(observed_order) or len(set(observed_order)) != len(rows):
        raise ValueError("complete audit candidate order or uniqueness differs")
    return audit


def pre_generation_exclusions(audit: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the durable, path-free exclusion ledger bound to the complete audit."""
    exclusions = audit.get("exclusions")
    if not isinstance(exclusions, list) or len(exclusions) != PRE_GENERATION_EXCLUSION_COUNT:
        raise ValueError("complete audit exclusion ledger differs from frozen policy")
    result = [
        {
            "source_sample_id": row["source_sample_id"],
            "shard": int(row["shard"]),
            "reason": row["reason"],
        }
        for row in exclusions
    ]
    result.sort(key=lambda row: (row["shard"], row["source_sample_id"]))
    if len({row["source_sample_id"] for row in result}) != len(result):
        raise ValueError("complete audit exclusion IDs are not unique")
    return result


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.weight = [1] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.weight[left_root] < self.weight[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.weight[left_root] += self.weight[right_root]


def leakage_assignments(rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Rebuild the frozen same-role exact/perceptual connected components."""
    groups = _UnionFind(len(rows))
    for role in ("input", "target", "reference"):
        for identity_kind in ("exact", "perceptual"):
            first: dict[str, int] = {}
            for index, row in enumerate(rows):
                if identity_kind == "exact":
                    identity = row["sha256"][role]
                elif role == "reference":
                    identity = row[role]["perceptual_ahash"]
                else:
                    identity = "|".join(row[role]["perceptual_ahash_3frame"])
                if identity in first:
                    groups.union(index, first[identity])
                else:
                    first[identity] = index
    components: dict[int, list[str]] = defaultdict(list)
    for index, row in enumerate(rows):
        components[groups.find(index)].append(row["source_sample_id"])
    result: dict[str, dict[str, str]] = {}
    for members in components.values():
        ordered = sorted(members)
        component_id = hashlib.sha256(("\n".join(ordered) + "\n").encode()).hexdigest()
        bucket = int(component_id[:16], 16) % 10_000
        split = "train" if bucket < 9_800 else "validation" if bucket < 9_900 else "test"
        for source_id in ordered:
            result[source_id] = {"component_id": component_id, "split": split}
    split_counts = defaultdict(int)
    for assignment in result.values():
        split_counts[assignment["split"]] += 1
    if dict(split_counts) != {"train": 77_802, "validation": 746, "test": 790}:
        raise ValueError("reconstructed leakage split differs from the frozen policy")
    return result


def _archive_map(source_census: dict[str, Any]) -> dict[int, dict[str, Any]]:
    source = source_census.get("source", {})
    if source.get("inventory_sha256") != SOURCE_INVENTORY_SHA256:
        raise ValueError("source census inventory differs")
    archives = source.get("objects")
    if not isinstance(archives, list) or len(archives) != 334:
        raise ValueError("source census archive inventory is incomplete")
    return {int(row["shard"]): row for row in archives}


def canonical_record(
    row: dict[str, Any],
    *,
    ordinal: int,
    assignment: dict[str, str],
    archive: dict[str, Any],
    strata: list[str],
    reason: str,
) -> dict[str, Any]:
    members = row["members"]
    return {
        "sample_id": canonical_sample_id(ordinal),
        "canonical_ordinal": ordinal,
        "source_sample_id": row["source_sample_id"],
        "split": assignment["split"],
        "leakage_component_id": assignment["component_id"],
        "instruction": row["prompt"]["instructions"][0],
        "strata": sorted(strata),
        "selection_reason": reason,
        "archive": {
            "bucket": RAW_BUCKET,
            **{key: archive[key] for key in ("shard", "key", "version_id", "etag", "bytes")},
        },
        "members": {
            role: {
                "path": members[role]["path"],
                "bytes": members[role]["bytes"],
                "crc32": members[role]["crc32"],
            }
            for role in ("prompt", "input", "target", "reference")
        },
        "input": {
            "bytes": members["input"]["bytes"],
            "sha256": row["sha256"]["input"],
            **{key: row["input"][key] for key in ("width", "height", "average_rate", "frame_count")},
        },
        "target": {
            "bytes": members["target"]["bytes"],
            "sha256": row["sha256"]["target"],
            **{key: row["target"][key] for key in ("width", "height", "average_rate", "frame_count")},
        },
        "reference": {
            "bytes": members["reference"]["bytes"],
            "sha256": row["sha256"]["reference"],
            "width": row["reference"]["width"],
            "height": row["reference"]["height"],
        },
    }


def _validate_record(record: Any) -> None:
    required = {
        "sample_id", "canonical_ordinal", "source_sample_id", "split",
        "leakage_component_id", "instruction", "strata", "selection_reason",
        "archive", "members", "input", "target", "reference",
    }
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError("generation record fields are invalid")
    if record["sample_id"] != canonical_sample_id(record["canonical_ordinal"]):
        raise ValueError("generation record sample ID is not canonical")
    if record["split"] not in {"train", "validation", "test"}:
        raise ValueError("generation record split is invalid")
    if not record["instruction"].strip() or len(record["leakage_component_id"]) != 64:
        raise ValueError("generation record instruction or component is invalid")
    if record["strata"] != sorted(set(record["strata"])) or not record["strata"]:
        raise ValueError("generation record strata are invalid")
    archive = record["archive"]
    if archive.get("bucket") != RAW_BUCKET or not archive.get("version_id"):
        raise ValueError("generation record archive identity is invalid")
    for role in ("prompt", "input", "target", "reference"):
        member = record["members"].get(role, {})
        if not member.get("path") or member.get("bytes", 0) <= 0 or len(member.get("crc32", "")) != 8:
            raise ValueError(f"generation record {role} member is invalid")
    for role in ("input", "target"):
        media = record[role]
        if media.get("bytes", 0) <= 0 or len(media.get("sha256", "")) != 64:
            raise ValueError(f"generation record {role} identity is invalid")
        if any(media.get(field, 0) <= 0 for field in ("width", "height", "frame_count")):
            raise ValueError(f"generation record {role} media facts are invalid")
    reference = record["reference"]
    if reference.get("bytes", 0) <= 0 or len(reference.get("sha256", "")) != 64:
        raise ValueError("generation record Reference identity is invalid")


def validate_generation_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    schema = manifest.get("schema_version")
    if schema not in {SELECTION_SCHEMA, FULL_MANIFEST_SCHEMA}:
        raise ValueError("unsupported Task 7 generation manifest schema")
    if manifest.get("task") != f"{TASK_ID}_{TASK_NAME}":
        raise ValueError("generation manifest Task identity differs")
    if manifest.get("source_inventory_sha256") != SOURCE_INVENTORY_SHA256:
        raise ValueError("generation manifest source inventory differs")
    if manifest.get("accepted_identity_sha256") != ACCEPTED_IDENTITY_SHA256:
        raise ValueError("generation manifest accepted identity differs")
    if manifest.get("source_full_unit_count") != EXPECTED_FULL_UNITS:
        raise ValueError("generation manifest audited accepted count differs")
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        raise ValueError("generation manifest samples must be a list")
    if schema == SELECTION_SCHEMA and len(samples) != VALIDATION_SAMPLE_COUNT:
        raise ValueError(
            f"Validation manifest must contain exactly {VALIDATION_SAMPLE_COUNT} samples"
        )
    if schema == FULL_MANIFEST_SCHEMA and not 0 < len(samples) <= EXPECTED_FULL_UNITS:
        raise ValueError("Full manifest sample count is outside the audited accepted range")
    for record in samples:
        _validate_record(record)
    ids = [record["sample_id"] for record in samples]
    if len(ids) != len(set(ids)) or ids != sorted(ids):
        raise ValueError("generation sample IDs must be unique and sorted")
    if schema == FULL_MANIFEST_SCHEMA:
        if manifest.get("source_candidate_count") != STRUCTURAL_CANDIDATE_COUNT:
            raise ValueError("Full manifest structural candidate count differs")
        if manifest.get("pre_generation_excluded_count") != PRE_GENERATION_EXCLUSION_COUNT:
            raise ValueError("Full manifest pre-generation exclusion count differs")
        exclusions = manifest.get("pre_generation_exclusions")
        if not isinstance(exclusions, list) or len(exclusions) != PRE_GENERATION_EXCLUSION_COUNT:
            raise ValueError("Full manifest exclusion ledger is incomplete")
        required_exclusion_fields = {"source_sample_id", "shard", "reason"}
        if any(not isinstance(row, dict) or set(row) != required_exclusion_fields for row in exclusions):
            raise ValueError("Full manifest exclusion fields are invalid")
        for row in exclusions:
            source_id = row["source_sample_id"]
            if (
                not isinstance(source_id, str)
                or len(source_id) != 32
                or any(character not in "0123456789abcdef" for character in source_id)
                or not isinstance(row["shard"], int)
                or not isinstance(row["reason"], str)
                or not row["reason"].strip()
            ):
                raise ValueError("Full manifest exclusion identity or rationale is invalid")
        if exclusions != sorted(exclusions, key=lambda row: (row["shard"], row["source_sample_id"])):
            raise ValueError("Full manifest exclusions are not in canonical order")
        if len({row["source_sample_id"] for row in exclusions}) != len(exclusions):
            raise ValueError("Full manifest exclusion IDs are not unique")
        generation_exclusions = manifest.get("generation_exclusions")
        generation_excluded_count = manifest.get("generation_excluded_count")
        if (
            not isinstance(generation_exclusions, list)
            or generation_excluded_count != len(generation_exclusions)
        ):
            raise ValueError("Full generation-time exclusion ledger is incomplete")
        required_generation_exclusion_fields = {
            "sample_id", "canonical_ordinal", "source_sample_id", "reason", "evidence"
        }
        if any(
            not isinstance(row, dict) or set(row) != required_generation_exclusion_fields
            for row in generation_exclusions
        ):
            raise ValueError("Full generation-time exclusion fields are invalid")
        for row in generation_exclusions:
            if row["sample_id"] != canonical_sample_id(row["canonical_ordinal"]):
                raise ValueError("Full generation-time exclusion sample ID is not canonical")
            if not all(
                isinstance(row[field], str) and row[field].strip()
                for field in ("source_sample_id", "reason", "evidence")
            ):
                raise ValueError("Full generation-time exclusion rationale is incomplete")
            if len(row["source_sample_id"]) != 32 or any(
                character not in "0123456789abcdef" for character in row["source_sample_id"]
            ):
                raise ValueError("Full generation-time exclusion source identity is invalid")
        if generation_exclusions != sorted(
            generation_exclusions, key=lambda row: row["canonical_ordinal"]
        ):
            raise ValueError("Full generation-time exclusions are not in canonical order")
        sample_ordinals = [record["canonical_ordinal"] for record in samples]
        excluded_ordinals = [row["canonical_ordinal"] for row in generation_exclusions]
        if sorted(sample_ordinals + excluded_ordinals) != list(range(EXPECTED_FULL_UNITS)):
            raise ValueError("Full accepted ordinals are not completely accounted")
        if len({row["source_sample_id"] for row in generation_exclusions}) != len(
            generation_exclusions
        ):
            raise ValueError("Full generation-time exclusion source IDs are not unique")
        if {record["source_sample_id"] for record in samples} & {
            row["source_sample_id"] for row in generation_exclusions
        }:
            raise ValueError("Full sample and generation-time exclusion rosters overlap")
        if manifest.get("full_sample_count") != len(samples):
            raise ValueError("Full manifest sample count field differs from its roster")
        if (
            len(samples)
            + len(generation_exclusions)
            + len(exclusions)
            != STRUCTURAL_CANDIDATE_COUNT
        ):
            raise ValueError("Full manifest candidate accounting does not reconcile")
    else:
        covered = {stratum for record in samples for stratum in record["strata"]}
        required = {
            "canonical:first", "canonical:last", "duration:short-tail",
            "payload:minimum", "payload:maximum", "reference:maximum",
            "split:validation", "split:test",
        }
        if not required.issubset(covered):
            raise ValueError("formal Validation does not cover every required risk stratum")
    return manifest


def load_generation_manifest(path: Path) -> dict[str, Any]:
    return validate_generation_manifest(json.loads(path.read_text(encoding="utf-8")))


def build_full_records(
    audit: dict[str, Any], source_census: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = audit["candidate_records"]
    assignments = leakage_assignments(rows)
    archives = _archive_map(source_census)
    return [
        canonical_record(
            row,
            ordinal=ordinal,
            assignment=assignments[row["source_sample_id"]],
            archive=archives[int(row["shard"])],
            strata=[f"split:{assignments[row['source_sample_id']]['split']}"],
            reason="Complete frozen Full roster in canonical shard and publisher-ID order.",
        )
        for ordinal, row in enumerate(rows)
    ]


def manifest_identity(manifest: dict[str, Any]) -> str:
    return digest(manifest)
