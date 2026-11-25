"""Load all unique shared-Raw motions as deterministic Task_331 candidates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import (
    CANDIDATE_INVENTORY_SCHEMA,
    CANDIDATE_INVENTORY_SHA256,
    CANDIDATE_INVENTORY_TASK_ID,
    DUPLICATE_MOTION_COUNT,
    LOGICAL_MOTION_COUNT,
    PHYSICAL_MOTION_COUNT,
    RAW_AUDIT_SHA256,
    SOURCE_CONTACT_ELIGIBLE_COUNT,
    SOURCE_CONTACT_INELIGIBLE_COUNT,
    SOURCE_INVENTORY_SHA256,
    SOURCE_REVISION,
    TACO_ASSET_AUDIT_SHA256,
)
from .models import Candidate


def load_candidates(
    path: Path,
    *,
    require_sealed: bool = False,
) -> tuple[dict[str, Any], list[Candidate]]:
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != CANDIDATE_INVENTORY_SHA256:
        if require_sealed:
            raise ValueError("formal generation requires the frozen source census")
        raise ValueError("source census SHA-256 does not match Task_331")
    try:
        census = json.loads(payload)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid source census JSON: {path}") from error
    if not isinstance(census, dict):
        raise TypeError("source census root must be an object")
    if (
        census.get("schema_version") != CANDIDATE_INVENTORY_SCHEMA
        or census.get("task_id") != CANDIDATE_INVENTORY_TASK_ID
        or census.get("dataset_revision") != SOURCE_REVISION
        or census.get("source_inventory_sha256") != SOURCE_INVENTORY_SHA256
        or census.get("raw_audit_sha256") != RAW_AUDIT_SHA256
        or census.get("asset_audit_sha256") != TACO_ASSET_AUDIT_SHA256
        or census.get("physical_motion_count") != PHYSICAL_MOTION_COUNT
        or census.get("logical_motion_count") != LOGICAL_MOTION_COUNT
        or census.get("duplicate_motion_count") != DUPLICATE_MOTION_COUNT
        or census.get("duplicate_content_mismatch_count") != 0
        or census.get("structural_eligible_motion_count")
        != SOURCE_CONTACT_ELIGIBLE_COUNT
        or census.get("structural_ineligible_motion_count")
        != SOURCE_CONTACT_INELIGIBLE_COUNT
    ):
        raise ValueError("source census does not match the verified shared Raw")
    rows = census.get("motions")
    if not isinstance(rows, list) or len(rows) != LOGICAL_MOTION_COUNT:
        raise ValueError("source census does not contain all unique logical motions")
    ordered = sorted(rows, key=lambda row: str(row.get("logical_motion", "")))
    logical = [row.get("logical_motion") for row in ordered if isinstance(row, dict)]
    if len(logical) != LOGICAL_MOTION_COUNT or len(logical) != len(set(logical)):
        raise ValueError(
            "source census logical identities are incomplete or duplicated"
        )
    candidates = [
        Candidate.from_motion_row(index, row) for index, row in enumerate(ordered)
    ]
    if len(candidates) != LOGICAL_MOTION_COUNT:
        raise ValueError("Task_331 must consider all unique source motions")
    summary = {
        "path": str(path),
        "sha256": digest,
        "sealed": True,
        "source_census_task_id": CANDIDATE_INVENTORY_TASK_ID,
        "logical_motion_count": LOGICAL_MOTION_COUNT,
        "candidate_count": len(candidates),
        "source_contact_eligible_count": SOURCE_CONTACT_ELIGIBLE_COUNT,
        "source_contact_ineligible_count_included": SOURCE_CONTACT_INELIGIBLE_COUNT,
        "raw_audit_sha256": census.get("raw_audit_sha256"),
        "asset_audit_sha256": census.get("asset_audit_sha256"),
    }
    return summary, candidates
