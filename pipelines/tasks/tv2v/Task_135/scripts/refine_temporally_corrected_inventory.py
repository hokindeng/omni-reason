#!/usr/bin/env python3
"""Apply audited residual offsets to a source-validated Task 135 inventory."""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from build_temporally_corrected_inventory import (
    OUTPUT_INVENTORY_SCHEMA,
    _candidate_exists,
    _load_object,
    _safe_write,
    _shift_member,
)
from src.pipeline.config import TEMPORAL_MAX_CUMULATIVE_CORRECTION_FRAMES

EXTENDED_AUDIT_SCHEMA = "task-135-extended-temporal-search-audit/1"
MAX_CUMULATIVE_OFFSET_FRAMES = TEMPORAL_MAX_CUMULATIVE_CORRECTION_FRAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--extended-audit", required=True, type=Path)
    parser.add_argument("--sdsd-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _apply_rewindow_delta(row: dict[str, object], delta: int) -> None:
    temporal = row.get("temporal_correction")
    if not isinstance(temporal, dict):
        raise ValueError("temporal correction is missing")
    base_input_start = int(row["input_start_frame"])
    base_input_end = int(row["input_end_frame"])
    row.update(
        {
            "input_start_frame": base_input_start + delta,
            "input_end_frame": base_input_end + delta,
            "target_start_frame": int(row["target_start_frame"]) + delta,
            "target_end_frame": int(row["target_end_frame"]) + delta,
            "first_input_frame_name": _shift_member(
                row["first_input_frame_name"], delta
            ),
            "last_input_frame_name": _shift_member(
                row["last_input_frame_name"], delta
            ),
            "first_target_frame_name": _shift_member(
                row["first_target_frame_name"], delta
            ),
            "last_target_frame_name": _shift_member(
                row["last_target_frame_name"], delta
            ),
        }
    )
    row["stable_key"] = (
        str(row["stable_key"]).rsplit("/start-", 1)[0]
        + f"/start-{base_input_start + delta:06d}"
    )
    temporal["publisher_target_start_frame"] = (
        int(temporal["publisher_target_start_frame"]) + delta
    )
    temporal["publisher_target_end_frame"] = (
        int(temporal["publisher_target_end_frame"]) + delta
    )
    temporal["publisher_first_target_frame_name"] = _shift_member(
        temporal["publisher_first_target_frame_name"], delta
    )
    temporal["publisher_last_target_frame_name"] = _shift_member(
        temporal["publisher_last_target_frame_name"], delta
    )
    temporal["rewindow_delta_frames"] = (
        int(temporal.get("rewindow_delta_frames", 0)) + delta
    )
    refinement = temporal.get("refinement")
    if not isinstance(refinement, dict):
        raise AssertionError("constructed refinement metadata is missing")
    refinement["rewindow_delta_frames"] = delta


def _validate_relation(row: dict[str, object]) -> None:
    temporal = row.get("temporal_correction")
    if not isinstance(temporal, dict):
        raise ValueError("temporal correction is missing")
    applied = temporal.get("applied_target_offset_frames")
    if (
        isinstance(applied, bool)
        or not isinstance(applied, int)
        or not -MAX_CUMULATIVE_OFFSET_FRAMES
        <= applied
        <= MAX_CUMULATIVE_OFFSET_FRAMES
    ):
        raise ValueError(f"{row['stable_key']}: cumulative offset is invalid")
    if (
        row.get("target_start_frame")
        != int(temporal["publisher_target_start_frame"]) + applied
        or row.get("target_end_frame")
        != int(temporal["publisher_target_end_frame"]) + applied
    ):
        raise ValueError(f"{row['stable_key']}: target/publisher relation differs")


def _candidate_exists_safely(
    root: Path, row: dict[str, object], delta: int
) -> bool:
    try:
        return _candidate_exists(root, row, delta)
    except ValueError as error:
        if "creates a negative frame" in str(error):
            return False
        raise


def main() -> int:
    args = parse_args()
    inventory = _load_object(args.inventory)
    audit = _load_object(args.extended_audit)
    if inventory.get("schema_version") != OUTPUT_INVENTORY_SCHEMA:
        raise ValueError("unsupported corrected inventory schema")
    if audit.get("schema_version") != EXTENDED_AUDIT_SCHEMA:
        raise ValueError("unsupported extended temporal audit schema")
    if not args.sdsd_root.is_dir():
        raise ValueError("--sdsd-root must be an existing directory")
    audit_inventory = audit.get("inputs", {}).get("inventory", {})
    if (
        audit_inventory.get("file") != args.inventory.name
        or audit_inventory.get("sha256") != _sha256(args.inventory)
    ):
        raise ValueError("extended audit is not bound to the supplied inventory")

    candidates = inventory.get("candidates")
    measurements = audit.get("measurements")
    if not isinstance(candidates, list) or not isinstance(measurements, list):
        raise ValueError("inventory or extended audit measurements are missing")
    if any(
        not isinstance(row, dict) or row.get("dataset") != "SDSD"
        for row in candidates
    ):
        raise ValueError("refinement requires one SDSD inventory")
    by_key: dict[str, dict[str, object]] = {}
    for row in measurements:
        if not isinstance(row, dict) or not isinstance(row.get("candidate_key"), str):
            raise ValueError("invalid extended temporal measurement")
        key = str(row["candidate_key"])
        if key in by_key:
            raise ValueError(f"duplicate extended temporal measurement: {key}")
        by_key[key] = row
    candidate_keys = {str(row["stable_key"]) for row in candidates}
    if not set(by_key) <= candidate_keys:
        raise ValueError("extended audit contains unknown candidates")

    corrected: list[dict[str, object]] = []
    applied_residual_count = 0
    expanded_indeterminate_count = 0
    for source_candidate in candidates:
        candidate = copy.deepcopy(source_candidate)
        key = str(candidate["stable_key"])
        temporal = candidate.get("temporal_correction")
        if not isinstance(temporal, dict):
            raise ValueError(f"{key}: temporal correction is missing")
        previous = temporal.get("applied_target_offset_frames")
        if isinstance(previous, bool) or not isinstance(previous, int):
            raise ValueError(f"{key}: previous correction is invalid")
        measurement = by_key.get(key)
        residual = 0
        expanded_indeterminate: bool | None = None
        best_offset: int | None = None
        best_margin: float | None = None
        if measurement is not None:
            expanded_indeterminate = measurement.get("expanded_radius_indeterminate")
            best_offset = measurement.get("expanded_radius_best_offset_frames")
            best_margin = measurement.get("expanded_radius_best_score_margin")
            if not isinstance(expanded_indeterminate, bool):
                raise ValueError(f"{key}: invalid expanded indeterminate flag")
            if (
                best_offset is not None
                and (isinstance(best_offset, bool) or not isinstance(best_offset, int))
            ):
                raise ValueError(f"{key}: invalid expanded offset")
            if measurement.get("expanded_radius_boundary_saturated") is True:
                raise ValueError(f"{key}: expanded offset remains boundary-saturated")
            expanded_indeterminate_count += expanded_indeterminate
            if not expanded_indeterminate:
                if best_offset in (None, 0):
                    raise ValueError(f"{key}: selected determinate residual is empty")
                residual = int(best_offset)
                applied_residual_count += 1
        cumulative = previous + residual
        if not -MAX_CUMULATIVE_OFFSET_FRAMES <= cumulative <= MAX_CUMULATIVE_OFFSET_FRAMES:
            raise ValueError(f"{key}: cumulative offset exceeds safety bound")
        if residual:
            candidate["target_start_frame"] = int(candidate["target_start_frame"]) + residual
            candidate["target_end_frame"] = int(candidate["target_end_frame"]) + residual
            candidate["first_target_frame_name"] = _shift_member(
                candidate["first_target_frame_name"], residual
            )
            candidate["last_target_frame_name"] = _shift_member(
                candidate["last_target_frame_name"], residual
            )
        temporal["applied_target_offset_frames"] = cumulative
        temporal["refinement"] = {
            "selected_for_extended_search": measurement is not None,
            "expanded_radius_frames": audit.get("radius_frames"),
            "expanded_radius_best_offset_frames": best_offset,
            "expanded_radius_best_score_margin": best_margin,
            "expanded_radius_indeterminate": expanded_indeterminate,
            "applied_residual_offset_frames": residual,
            "cumulative_offset_before_frames": previous,
            "cumulative_offset_after_frames": cumulative,
            "rewindow_delta_frames": 0,
        }
        corrected.append(candidate)

    grouped: dict[str, list[dict[str, object]]] = collections.defaultdict(list)
    for row in corrected:
        grouped[str(row["stable_key"]).rsplit("/start-", 1)[0]].append(row)
    refinement_rewindowed_count = 0
    refinement_boundary_overlap_count = 0
    for rows in grouped.values():
        common = [
            delta
            for delta in range(-MAX_CUMULATIVE_OFFSET_FRAMES, MAX_CUMULATIVE_OFFSET_FRAMES + 1)
            if all(
                _candidate_exists_safely(args.sdsd_root, row, delta)
                for row in rows
            )
        ]
        if common:
            deltas = [min(common, key=lambda value: (abs(value), value))] * len(rows)
        else:
            refinement_boundary_overlap_count += len(rows)
            deltas = []
            for row in rows:
                valid = [
                    delta
                    for delta in range(
                        -MAX_CUMULATIVE_OFFSET_FRAMES,
                        MAX_CUMULATIVE_OFFSET_FRAMES + 1,
                    )
                    if _candidate_exists_safely(args.sdsd_root, row, delta)
                ]
                if not valid:
                    raise ValueError(
                        f"{row['stable_key']}: no source-valid refinement rewindow"
                    )
                deltas.append(min(valid, key=lambda value: (abs(value), value)))
        for row, delta in zip(rows, deltas):
            _apply_rewindow_delta(row, delta)
            refinement_rewindowed_count += delta != 0
            if not _candidate_exists_safely(args.sdsd_root, row, 0):
                raise AssertionError("refined candidate still has missing members")
            _validate_relation(row)

    stable_keys = [str(row["stable_key"]) for row in corrected]
    if len(stable_keys) != len(set(stable_keys)):
        raise ValueError("temporal refinement creates duplicate stable keys")
    offset_counts = collections.Counter(
        str(row["temporal_correction"]["applied_target_offset_frames"])
        for row in corrected
    )
    total_rewindowed = sum(
        int(row["temporal_correction"].get("rewindow_delta_frames", 0)) != 0
        for row in corrected
    )

    output = copy.deepcopy(inventory)
    output.update(
        {
            "schema_version": OUTPUT_INVENTORY_SCHEMA,
            "refined_from_inventory": {
                "file": args.inventory.name,
                "sha256": _sha256(args.inventory),
                "schema_version": OUTPUT_INVENTORY_SCHEMA,
            },
            "temporal_refinement": {
                "file": args.extended_audit.name,
                "sha256": _sha256(args.extended_audit),
                "schema_version": EXTENDED_AUDIT_SCHEMA,
                "maximum_cumulative_offset_frames": (
                    MAX_CUMULATIVE_OFFSET_FRAMES
                ),
            },
            "temporal_correction_complete": True,
            "temporal_correction_source_bounds_verified": True,
            "temporal_refinement_selected_candidate_count": len(by_key),
            "temporal_refinement_applied_residual_candidate_count": (
                applied_residual_count
            ),
            "temporal_refinement_indeterminate_candidate_count": (
                expanded_indeterminate_count
            ),
            "refinement_rewindowed_candidate_count": refinement_rewindowed_count,
            "refinement_boundary_overlap_repair_candidate_count": (
                refinement_boundary_overlap_count
            ),
            "rewindowed_candidate_count": total_rewindowed,
            "applied_target_offset_counts": dict(
                sorted(offset_counts.items(), key=lambda item: int(item[0]))
            ),
            "candidates": corrected,
        }
    )
    _safe_write(args.output, output)
    print(
        json.dumps(
            {
                "output": args.output.name,
                "candidate_count": len(corrected),
                "selected_candidate_count": len(by_key),
                "applied_residual_candidate_count": applied_residual_count,
                "expanded_indeterminate_candidate_count": expanded_indeterminate_count,
                "source_bounds_verified": True,
                "refinement_rewindowed_candidate_count": (
                    refinement_rewindowed_count
                ),
                "refinement_boundary_overlap_repair_candidate_count": (
                    refinement_boundary_overlap_count
                ),
                "applied_target_offset_counts": output[
                    "applied_target_offset_counts"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
