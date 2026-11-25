#!/usr/bin/env python3
"""Create the deterministic Task 420 Full selection from the locked census."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


TASK_ID = "Task_420"
TASK_NAME = "rgb_to_event_camera_motion_translation"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def raw_sequence(record: dict) -> dict:
    return {
        "split": record["split"],
        "sequence": record["sequence"],
        "events_left": record["objects"]["events_left"],
        "calibration": record["objects"]["calibration"],
        "images_rectified_left": record["objects"]["images_rectified_left"],
        "image_timestamps_url": record["urls"]["image_timestamps"],
        "image_exposure_timestamps_left_url": record["urls"]["image_exposure_timestamps_left"],
    }


def build_full_selection(inventory_dir: Path, pixel_dir: Path) -> dict:
    inventory_summary_path = inventory_dir / "summary.json"
    sequence_inventory_path = inventory_dir / "sequence_inventory.json"
    pixel_summary_path = pixel_dir / "summary.json"
    inventory_summary = json.loads(inventory_summary_path.read_text())
    sequence_inventory = json.loads(sequence_inventory_path.read_text())
    pixel_summary = json.loads(pixel_summary_path.read_text())

    if not pixel_summary.get("scale_pass"):
        raise ValueError("locked pixel census did not pass the scale gate")
    if pixel_summary.get("sequence_count") != inventory_summary.get("sequence_count"):
        raise ValueError("pixel census and inventory sequence counts disagree")

    inventories = {
        (record["split"], record["sequence"]): record
        for record in sequence_inventory
    }
    if len(inventories) != len(sequence_inventory):
        raise ValueError("duplicate split/sequence in inventory")

    windows = []
    sequence_hashes = {}
    for key in sorted(inventories):
        split, sequence = key
        path = pixel_dir / "sequences" / f"{split}__{sequence}.json"
        payload = json.loads(path.read_text())
        if (payload.get("split"), payload.get("sequence")) != key:
            raise ValueError(f"pixel census identity mismatch: {path}")
        sequence_hashes[f"{split}/{sequence}"] = sha256_file(path)
        for window in payload["windows"]:
            if not window.get("qualified"):
                continue
            if (window.get("split"), window.get("sequence")) != key:
                raise ValueError(f"window identity mismatch: {window.get('candidate_id')}")
            start = int(window["start_frame"])
            end = int(window["end_frame_exclusive"])
            if end - start != 40:
                raise ValueError(f"Full window is not 40 frames: {window['candidate_id']}")
            windows.append({
                "candidate_id": window["candidate_id"],
                "split": split,
                "sequence": sequence,
                "start_frame": start,
                "end_frame_exclusive": end,
                "start_timestamp_us": window["start_timestamp_us"],
                "end_timestamp_us": window["end_timestamp_us"],
                "sync_ok": window["sync_ok"],
                "motion_pass": window["motion_pass"],
                "quality_pass": window["quality_pass"],
                "privacy_pass": window["privacy_pass"],
                "qualified": window["qualified"],
            })

    windows.sort(key=lambda item: (
        item["split"], item["sequence"], item["start_frame"], item["candidate_id"]
    ))
    candidate_ids = [window["candidate_id"] for window in windows]
    if len(candidate_ids) != len(set(candidate_ids)):
        raise ValueError("duplicate candidate_id in Full selection")
    if len(windows) != pixel_summary.get("qualified_count"):
        raise ValueError(
            f"qualified count drift: selected {len(windows)} != summary {pixel_summary.get('qualified_count')}"
        )
    if {window["split"] for window in windows} != {"test", "train"}:
        raise ValueError("Full selection must cover both official splits")

    ordered_windows = [
        {**window, "sample_order": order}
        for order, window in enumerate(windows)
    ]
    selected_keys = {(window["split"], window["sequence"]) for window in windows}
    raw_sequences = [raw_sequence(inventories[key]) for key in sorted(selected_keys)]
    return {
        "schema": "task420-dsec-full-selection/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "selection_rule": "all_locked_census_qualified_windows_sorted_by_split_sequence_start_frame",
        "inventory_summary_sha256": sha256_file(inventory_summary_path),
        "sequence_inventory_sha256": sha256_file(sequence_inventory_path),
        "pixel_census_summary_sha256": sha256_file(pixel_summary_path),
        "pixel_sequence_sha256s": sequence_hashes,
        "scale_qualified_count": pixel_summary["qualified_count"],
        "selected_count": len(ordered_windows),
        "source_sequence_count": len(raw_sequences),
        "estimated_event_archive_bytes": sum(
            record["events_left"]["content_length"] for record in raw_sequences
        ),
        "raw_sequences": raw_sequences,
        "windows": ordered_windows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-dir", required=True, type=Path)
    parser.add_argument("--pixel-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"create-only refusal: output exists: {args.output}")
    payload = build_full_selection(args.inventory_dir, args.pixel_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps({
        key: payload[key]
        for key in ("selected_count", "source_sequence_count", "estimated_event_archive_bytes")
    }, indent=2))


if __name__ == "__main__":
    main()
