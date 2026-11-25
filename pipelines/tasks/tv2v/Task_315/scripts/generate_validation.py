#!/usr/bin/env python3
"""Generate the sealed Task 315 Gate B Validation selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit
from src.pipeline import Task315Pipeline
from src.pipeline.config import OUTPUT_FRAME_WINDOWS, TASK_ID, TASK_NAME


def digest_without(document: dict, field: str) -> str:
    payload = dict(document)
    payload.pop(field, None)
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def validate_selection(selection: dict, inventory: dict) -> list[int]:
    expected_reasons = [
        "low_occlusion",
        "heavy_partial_occlusion",
        "disappearance_reappearance",
        "large_object_pose_change",
        "multiple_modeled_objects",
        "fisheye_frame_boundary",
        "lowest_accepted_modal_visibility",
        "participant_sequence_diversity",
    ]
    expected_keys = {
        "schema_version",
        "task",
        "source_inventory_digest",
        "source_clip_count",
        "sample_count",
        "participant_count",
        "sequence_count",
        "entries",
        "selection_digest",
    }
    if not isinstance(selection, dict) or set(selection) != expected_keys:
        raise ValueError("Validation selection fields are not canonical")
    if selection.get("schema_version") != "task315-validation-selection/2":
        raise ValueError("unsupported Task 315 Validation selection")
    if selection.get("task") != f"{TASK_ID}_{TASK_NAME}":
        raise ValueError("Validation selection task identity mismatch")
    if selection.get("selection_digest") != digest_without(selection, "selection_digest"):
        raise ValueError("Validation selection digest mismatch")
    if selection.get("source_inventory_digest") != inventory["inventory_digest"]:
        raise ValueError("Validation selection is not bound to the source inventory")
    entries = selection.get("entries")
    if (
        not isinstance(entries, list)
        or len(entries) != 8
        or selection.get("source_clip_count") != 8
        or selection.get("sample_count") != 8 * len(OUTPUT_FRAME_WINDOWS)
    ):
        raise ValueError(
            "Validation selection must contain eight source clips and 16 output samples"
        )
    eligible = [entry for entry in inventory["entries"] if entry["eligible"]]
    by_clip = {entry["clip_id"]: (ordinal, entry) for ordinal, entry in enumerate(eligible)}
    entry_keys = {
        "selection_order",
        "reason",
        "clip_id",
        "eligible_ordinal",
        "sample_ids",
        "participant_id",
        "sequence_id",
        "selection_metrics",
    }
    for order, (entry, reason) in enumerate(zip(entries, expected_reasons)):
        if not isinstance(entry, dict) or set(entry) != entry_keys:
            raise ValueError("Validation selection entry fields are not canonical")
        if entry["selection_order"] != order or entry["reason"] != reason:
            raise ValueError("Validation selection strata/order mismatch")
        if entry["clip_id"] not in by_clip:
            raise ValueError("Validation selection contains an ineligible clip")
        eligible_ordinal, source = by_clip[entry["clip_id"]]
        expected = {
            "eligible_ordinal": eligible_ordinal,
            "sample_ids": [
                f"{TASK_ID}_{TASK_NAME}_{eligible_ordinal * 2 + index:09d}"
                for index in range(len(OUTPUT_FRAME_WINDOWS))
            ],
            "participant_id": source["participant_id"],
            "sequence_id": source["sequence_id"],
            "selection_metrics": source["selection_metrics"],
        }
        if any(entry[field] != value for field, value in expected.items()):
            raise ValueError("Validation selection entry drifts from the source inventory")
    clip_ids = [entry["clip_id"] for entry in entries]
    if len(clip_ids) != len(set(clip_ids)):
        raise ValueError("Validation selection contains duplicate clips")
    participants = {entry["participant_id"] for entry in entries}
    sequences = {entry["sequence_id"] for entry in entries}
    if (
        selection.get("participant_count") != len(participants)
        or selection.get("sequence_count") != len(sequences)
        or len(participants) < 6
        or len(sequences) != 8
    ):
        raise ValueError("Validation selection diversity contract is not satisfied")
    return clip_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=TASK_ROOT / "config" / "candidate_inventory.json",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=TASK_ROOT / "config" / "validation_selection.json",
    )
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if inventory.get("inventory_digest") != digest_without(inventory, "inventory_digest"):
        raise ValueError("source inventory digest mismatch")
    clip_ids = validate_selection(selection, inventory)
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    result = Task315Pipeline(
        args.source_root,
        args.output,
        commit,
        inventory=args.inventory,
    ).run(clip_ids=clip_ids)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
