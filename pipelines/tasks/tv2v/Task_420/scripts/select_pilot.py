#!/usr/bin/env python3
"""Create a deterministic eight-window, risk-stratified DSEC Gate B plan."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SEQUENCES = (
    ("test", "thun_01_a"),
    ("train", "thun_00_a"),
    ("train", "interlaken_00_c"),
    ("train", "zurich_city_04_e"),
    ("train", "zurich_city_11_a"),
    ("train", "zurich_city_02_a"),
    ("test", "zurich_city_13_a"),
    ("test", "zurich_city_13_b"),
    ("test", "zurich_city_14_a"),
    ("test", "zurich_city_14_b"),
)

RISK_EXTREMA = (
    ("motion_mean_absdiff", min, "motion-mean:minimum"),
    ("motion_mean_absdiff", max, "motion-mean:maximum"),
    ("motion_changed_fraction", min, "changed-area:minimum"),
    ("motion_changed_fraction", max, "changed-area:maximum"),
    ("edge_change_fraction", min, "edge-change:minimum"),
    ("edge_change_fraction", max, "edge-change:maximum"),
    ("min_luma_mean", min, "luma-mean:minimum"),
    ("min_luma_mean", max, "luma-mean:maximum"),
    ("min_luma_std", min, "luma-contrast:minimum"),
    ("min_luma_std", max, "luma-contrast:maximum"),
)


def choose_three(windows):
    ordered = sorted(windows, key=lambda window: window["start_frame"])
    if len(ordered) < 3:
        raise RuntimeError("sequence has fewer than three qualified windows")
    groups = []
    for group_index in range(3):
        left = group_index * len(ordered) // 3
        right = (group_index + 1) * len(ordered) // 3
        groups.append(ordered[left:right])
    return [
        {
            **max(
            group,
            key=lambda window: (
                window["motion_mean_absdiff"],
                window["motion_changed_fraction"],
                -window["start_frame"],
            ),
            ),
            "temporal_position": ("early", "middle", "late")[group_index],
        }
        for group_index, group in enumerate(groups)
    ]


def choose_eight(candidates):
    selected = {}
    for field, operation, label in RISK_EXTREMA:
        chosen = operation(
            candidates,
            key=lambda window: (window[field], window["candidate_id"]),
        )
        record = selected.setdefault(chosen["candidate_id"], {**chosen, "risk_strata": []})
        record["risk_strata"].append(label)
    if len(selected) != 8:
        raise RuntimeError(
            f"risk-extrema selection must produce exactly 8 unique windows, got {len(selected)}"
        )
    return list(selected.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-dir", required=True, type=Path)
    parser.add_argument("--pixel-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"create-only refusal: output exists: {args.output}")
    pixel_summary = json.loads((args.pixel_dir / "summary.json").read_text())
    if not pixel_summary["scale_pass"] or pixel_summary["qualified_count"] < 1000:
        raise SystemExit("scale gate is not satisfied")
    inventories = {
        (record["split"], record["sequence"]): record
        for record in json.loads((args.inventory_dir / "sequence_inventory.json").read_text())
    }
    candidates = []
    raw_sequences = {}
    for split, sequence in SEQUENCES:
        record = inventories[(split, sequence)]
        pixels = json.loads((args.pixel_dir / "sequences" / f"{split}__{sequence}.json").read_text())
        chosen = choose_three([window for window in pixels["windows"] if window["qualified"]])
        raw_sequences[(split, sequence)] = {
            "split": split,
            "sequence": sequence,
            "events_left": record["objects"]["events_left"],
            "calibration": record["objects"]["calibration"],
            "images_rectified_left": record["objects"]["images_rectified_left"],
            "image_timestamps_url": record["urls"]["image_timestamps"],
            "image_exposure_timestamps_left_url": record["urls"]["image_exposure_timestamps_left"],
        }
        for window in chosen:
            candidates.append({
                **window,
                "image_indices": list(range(window["start_frame"], window["end_frame_exclusive"])),
            })
    selected = choose_eight(candidates)
    selected = [
        {**window, "pilot_order": order}
        for order, window in enumerate(selected)
    ]
    selected_keys = {(window["split"], window["sequence"]) for window in selected}
    retained_sequences = [
        raw_sequences[key] for key in SEQUENCES if key in selected_keys
    ]
    payload = {
        "schema": "task420-dsec-pilot-selection/1",
        "task_id": "Task_420",
        "task_name": "rgb_to_event_camera_motion_translation",
        "selection_rule": "thirty_temporal_candidates_then_eight_unique_risk_extrema",
        "pixel_census_summary_sha256": hashlib.sha256((args.pixel_dir / "summary.json").read_bytes()).hexdigest(),
        "scale_qualified_count": pixel_summary["qualified_count"],
        "selected_count": len(selected),
        "candidate_pool_count": len(candidates),
        "source_sequence_count": len(retained_sequences),
        "estimated_event_archive_bytes": sum(record["events_left"]["content_length"] for record in retained_sequences),
        "raw_sequences": retained_sequences,
        "windows": selected,
    }
    if len(selected) != 8 or len({window["candidate_id"] for window in selected}) != 8:
        raise RuntimeError("pilot selection count or uniqueness failure")
    if {window["split"] for window in selected} != {"train", "test"}:
        raise RuntimeError("pilot selection must cover both official splits")
    if {window["temporal_position"] for window in selected} != {"early", "middle", "late"}:
        raise RuntimeError("pilot selection must cover all temporal positions")
    observed_risks = {risk for window in selected for risk in window["risk_strata"]}
    if observed_risks != {record[2] for record in RISK_EXTREMA}:
        raise RuntimeError("pilot selection does not cover every declared risk extremum")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: payload[key] for key in ("selected_count", "source_sequence_count", "estimated_event_archive_bytes", "scale_qualified_count")}, indent=2))


if __name__ == "__main__":
    main()
