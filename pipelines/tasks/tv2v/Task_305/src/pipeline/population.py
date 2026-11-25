"""Deterministic risk stratification for Task305 human-review cohorts."""

from __future__ import annotations

import hashlib
from typing import Any

RISK_STRATA = (
    ("privacy_candidates", "privacy_candidate_box_count", True),
    ("minimum_planar_span", "planar_span", False),
    ("maximum_planar_path_length", "planar_path_length", True),
    ("maximum_archive_bytes", "archive_bytes", True),
)


def select_gate_b_cohort(candidates: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Select exactly eight unique candidates: four easy and four hard."""
    if len(candidates) < 8:
        raise ValueError("Gate B risk cohort requires at least eight candidates")
    selected: list[dict[str, str]] = []
    used_logical_ids: set[str] = set()
    used_environments: set[str] = set()
    for difficulty in ("Data_easy", "Data_hard"):
        available = [row for row in candidates if row["difficulty"] == difficulty]
        if len(available) < 4:
            raise ValueError(f"Gate B risk cohort needs four {difficulty} candidates")
        for label, field, reverse in RISK_STRATA:
            ordered = sorted(
                available,
                key=lambda row: (
                    -float(row[field]) if reverse else float(row[field]),
                    row["logical_id"],
                ),
            )
            unselected = [
                row for row in ordered if row["logical_id"] not in used_logical_ids
            ]
            if not unselected:
                raise ValueError("Gate B risk strata could not produce unique samples")
            different_environment = [
                row for row in unselected if row["environment"] not in used_environments
            ]
            chosen = (different_environment or unselected)[0]
            used_logical_ids.add(chosen["logical_id"])
            used_environments.add(chosen["environment"])
            selected.append(
                {
                    "logical_id": chosen["logical_id"],
                    "difficulty": difficulty,
                    "risk_stratum": label,
                }
            )
    if (
        len(selected) != 8
        or len({row["logical_id"] for row in selected}) != 8
        or sum(row["difficulty"] == "Data_easy" for row in selected) != 4
        or sum(row["difficulty"] == "Data_hard" for row in selected) != 4
    ):
        raise AssertionError("Gate B cohort cardinality/stratification invariant failed")
    return selected


def validate_sealed_population(value: dict[str, Any]) -> dict[str, Any]:
    """Fail closed unless a population census is complete and internally sealed."""
    from .source import (
        MIXED_CONTENT_KEYS,
        SOURCE_TARTANAIR,
        TARTANAIR_MANIFEST_SHA256,
        canonical_json,
        mixed_candidate_sort_key,
    )

    if not isinstance(value, dict):
        raise TypeError("population census must be a JSON object")
    candidates = value.get("candidates")
    archives = value.get("archives")
    exclusions = value.get("exclusions")
    cohort = value.get("gate_b_cohort")
    detector_sha256 = value.get("detector_sha256")
    if (
        value.get("schema_version") != "task305-tartanair-population-census/1"
        or value.get("task_id") != "Task_305"
        or value.get("source_family") != SOURCE_TARTANAIR
        or value.get("manifest_sha256") != TARTANAIR_MANIFEST_SHA256
        or value.get("archive_count") != 148
        or value.get("missing_archive_count") != 0
        or value.get("privacy_screen_missing_count") != 0
        or value.get("exact_duplicate_group_count") != 0
        or value.get("detector_digest_count") != 1
        or not isinstance(detector_sha256, list)
        or len(detector_sha256) != 1
        or not isinstance(candidates, list)
        or not isinstance(archives, list)
        or not isinstance(exclusions, list)
        or not isinstance(cohort, list)
        or len(archives) != 148
        or len(candidates) != value.get("eligible_count")
        or len(exclusions) != value.get("excluded_count")
        or value.get("privacy_screen_missing_logical_ids") != []
        or value.get("exact_duplicate_groups") != []
        or value.get("status") != "PASS"
    ):
        raise ValueError("population census is incomplete or failed")
    archive_by_path: dict[str, dict[str, Any]] = {}
    for archive in archives:
        if not isinstance(archive, dict):
            raise TypeError("population archive rows must be objects")
        official_path = archive.get("official_path")
        if not isinstance(official_path, str) or official_path in archive_by_path:
            raise ValueError("population archive identity is invalid or duplicated")
        archive_by_path[official_path] = archive
    expected = sorted(
        candidates,
        key=lambda row: mixed_candidate_sort_key(
            SOURCE_TARTANAIR, row["logical_id"]
        ),
    )
    if candidates != expected:
        raise ValueError("population candidates are not canonically ordered")
    logical_ids: set[str] = set()
    for candidate in candidates:
        logical_id = candidate.get("logical_id")
        archive = archive_by_path.get(candidate.get("archive_official_path"))
        content = candidate.get("content")
        screen = candidate.get("privacy_technical_screen")
        if (
            not isinstance(logical_id, str)
            or logical_id in logical_ids
            or not isinstance(archive, dict)
            or candidate.get("archive_bytes") != archive.get("bytes")
            or candidate.get("archive_sha256") != archive.get("sha256")
            or candidate.get("archive_version_id") != archive.get("version_id")
            or not isinstance(content, dict)
            # JSON object member order is not part of the sealed content identity.
            or set(content) != set(MIXED_CONTENT_KEYS)
            or not isinstance(screen, dict)
            or screen.get("frames_screened") != 60
            or screen.get("status") != "screen-complete"
            or not isinstance(screen.get("face_candidate_box_count"), int)
            or isinstance(screen.get("face_candidate_box_count"), bool)
            or not isinstance(screen.get("plate_candidate_box_count"), int)
            or isinstance(screen.get("plate_candidate_box_count"), bool)
            or screen.get("face_candidate_box_count") < 0
            or screen.get("plate_candidate_box_count") < 0
            or candidate.get("privacy_candidate_box_count")
            != screen.get("face_candidate_box_count")
            + screen.get("plate_candidate_box_count")
        ):
            raise ValueError("population candidate binding is invalid")
        logical_ids.add(logical_id)
    if select_gate_b_cohort(candidates) != cohort:
        raise ValueError("population Gate B cohort is not the frozen risk selection")
    digest = value.get("population_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("population digest is invalid")
    digest_value = dict(value)
    digest_value["population_sha256"] = ""
    if hashlib.sha256(canonical_json(digest_value).encode("utf-8")).hexdigest() != digest:
        raise ValueError("population digest does not match canonical content")
    return value
