#!/usr/bin/env python3
"""Freeze an eight-sample, risk-stratified Gate B selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def percentile(rows: list[dict[str, object]], field: str, fraction: float) -> dict[str, object]:
    ordered = sorted(rows, key=lambda row: (float(row[field]), int(row["index"])))
    position = round((len(ordered) - 1) * fraction)
    return ordered[position]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory_bytes = args.candidate_inventory.read_bytes()
    inventory = json.loads(inventory_bytes)
    rows = list(inventory["candidates"])
    by_split = {
        split: [row for row in rows if row["split"] == split]
        for split in ("train", "val", "test")
    }
    choices = [
        ("train_min_duration", percentile(by_split["train"], "target_frames", 0.0)),
        ("train_median_duration", percentile(by_split["train"], "target_frames", 0.5)),
        ("train_max_duration", percentile(by_split["train"], "target_frames", 1.0)),
        ("train_late_boundary", percentile(by_split["train"], "start_seconds", 0.99)),
        ("val_median_duration", percentile(by_split["val"], "target_frames", 0.5)),
        ("val_late_boundary", percentile(by_split["val"], "start_seconds", 0.99)),
        ("test_median_duration", percentile(by_split["test"], "target_frames", 0.5)),
        ("test_late_boundary", percentile(by_split["test"], "start_seconds", 0.99)),
    ]
    indexes = [int(row["index"]) for _, row in choices]
    if len(indexes) != len(set(indexes)):
        raise RuntimeError("risk strata selected duplicate candidates")
    payload = {
        "schema_version": "task586-gate-b-selection/1",
        "task_id": "Task_586",
        "candidate_inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        "sample_count": len(choices),
        "selections": [
            {
                "stratum": stratum,
                "index": int(row["index"]),
                "sample_id": (
                    "Task_586_how2sign_asl_sentence_prefix_reconstruction_"
                    f"{int(row['index']):09d}"
                ),
                "split": row["split"],
                "video_id": row["video_id"],
                "sentence_name": row["sentence_name"],
                "start_seconds": row["start_seconds"],
                "end_seconds": row["end_seconds"],
                "target_frames": row["target_frames"],
                "input_frames": int(row["target_frames"]) - int(row["split_frame"]),
            }
            for stratum, row in choices
        ],
    }
    payload["selection_content_sha256"] = hashlib.sha256(
        canonical_json(payload)
    ).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_json(payload))
    print(json.dumps({"status": "PASS", "selected_indexes": indexes}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

