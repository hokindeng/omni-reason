#!/usr/bin/env python3
"""Select eight risk-stratified Gate B clips from the complete frozen census."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import OUTPUT_FRAME_WINDOWS, TASK_ID, TASK_NAME
from src.pipeline.hot3d import load_source_candidates
from src.pipeline.pipeline import _load_eligibility_inventory


def canonical_digest(document: dict) -> str:
    payload = dict(document)
    payload.pop("selection_digest", None)
    rendered = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = load_source_candidates(args.source_root)
    validated = _load_eligibility_inventory(args.inventory, candidates)
    document = json.loads(args.inventory.read_text(encoding="utf-8"))
    eligible = [entry for entry in document["entries"] if entry["eligible"]]
    sample_ordinals = {
        plan.candidate.clip_id: plan.sample_ordinal for plan in validated.plans
    }
    criteria: list[tuple[str, Callable[[dict], float], Callable[[dict], bool]]] = [
        (
            "low_occlusion",
            lambda entry: entry["selection_metrics"]["mean_modal_to_amodal_ratio"],
            lambda _entry: True,
        ),
        (
            "heavy_partial_occlusion",
            lambda entry: 1.0
            - entry["selection_metrics"]["mean_modal_to_amodal_ratio"],
            lambda _entry: True,
        ),
        (
            "disappearance_reappearance",
            lambda entry: entry["selection_metrics"]["max_internal_modal_gap_frames"],
            lambda entry: entry["selection_metrics"]["reappearing_identity_count"] > 0,
        ),
        (
            "large_object_pose_change",
            lambda entry: (
                entry["selection_metrics"]["max_object_translation_m"]
                + entry["selection_metrics"]["max_object_rotation_degrees"] / 180.0
            ),
            lambda _entry: True,
        ),
        (
            "multiple_modeled_objects",
            lambda entry: entry["selection_metrics"]["object_instance_count"],
            lambda entry: entry["selection_metrics"]["object_instance_count"] > 1,
        ),
        (
            "fisheye_frame_boundary",
            lambda entry: entry["selection_metrics"]["boundary_observation_count"],
            lambda entry: entry["selection_metrics"]["boundary_observation_count"] > 0,
        ),
        (
            "lowest_accepted_modal_visibility",
            lambda entry: -entry["selection_metrics"]["min_modal_to_amodal_ratio"],
            lambda _entry: True,
        ),
        (
            "participant_sequence_diversity",
            lambda entry: entry["selection_metrics"]["mean_modal_to_amodal_ratio"],
            lambda _entry: True,
        ),
    ]
    selected: list[tuple[str, dict]] = []
    selected_clip_ids: set[int] = set()
    selected_participants: set[str] = set()
    selected_sequences: set[str] = set()
    for reason, score, predicate in criteria:
        available = [
            entry
            for entry in eligible
            if entry["clip_id"] not in selected_clip_ids and predicate(entry)
        ]
        if not available:
            raise ValueError(f"complete census cannot satisfy Validation stratum: {reason}")
        chosen = max(
            available,
            key=lambda entry: (
                entry["participant_id"] not in selected_participants,
                entry["sequence_id"] not in selected_sequences,
                score(entry),
                -entry["ordinal"],
            ),
        )
        selected.append((reason, chosen))
        selected_clip_ids.add(chosen["clip_id"])
        selected_participants.add(chosen["participant_id"])
        selected_sequences.add(chosen["sequence_id"])
    output_entries = []
    for selection_order, (reason, entry) in enumerate(selected):
        sample_ordinal = sample_ordinals[entry["clip_id"]]
        output_entries.append(
            {
                "selection_order": selection_order,
                "reason": reason,
                "clip_id": entry["clip_id"],
                "eligible_ordinal": sample_ordinal,
                "sample_ids": [
                    f"{TASK_ID}_{TASK_NAME}_{sample_ordinal * 2 + index:09d}"
                    for index in range(len(OUTPUT_FRAME_WINDOWS))
                ],
                "participant_id": entry["participant_id"],
                "sequence_id": entry["sequence_id"],
                "selection_metrics": entry["selection_metrics"],
            }
        )
    selection = {
        "schema_version": "task315-validation-selection/2",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "source_inventory_digest": document["inventory_digest"],
        "source_clip_count": len(output_entries),
        "sample_count": len(OUTPUT_FRAME_WINDOWS) * len(output_entries),
        "participant_count": len(selected_participants),
        "sequence_count": len(selected_sequences),
        "entries": output_entries,
        "selection_digest": "",
    }
    selection["selection_digest"] = canonical_digest(selection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
