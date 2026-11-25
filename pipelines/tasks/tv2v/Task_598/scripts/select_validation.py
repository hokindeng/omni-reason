#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import load_inventory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Select eight Task_598 Gate B candidates")
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    inventory = load_inventory(args.inventory)
    connection = sqlite3.connect(f"file:{Path(args.database).resolve()}?mode=ro", uri=True)
    candidates = []
    for sample_index, source_candidate in enumerate(inventory["candidates"], start=1):
        candidate = dict(source_candidate)
        candidate["sample_index"] = sample_index
        row = connection.execute(
            "SELECT atom_count, adsorbate_atom_count, symbols_json FROM systems WHERE sid = ?",
            (candidate["system_id"],),
        ).fetchone()
        if row is None:
            raise ValueError(f"inventory system missing from database: {candidate['system_id']}")
        candidate["atom_count"] = row[0]
        candidate["adsorbate_atom_count"] = row[1]
        candidate["elements"] = dict(sorted(Counter(json.loads(row[2])).items()))
        candidates.append(candidate)
    connection.close()
    if len(candidates) < 8:
        raise ValueError("Gate B selection requires at least eight candidates")
    proposals = [
        ("shortest_trajectory", min(candidates, key=lambda x: (x["snapshot_count"], x["order_key"]))),
        ("longest_trajectory", max(candidates, key=lambda x: (x["snapshot_count"], x["order_key"]))),
        ("lowest_input_motion", min(candidates, key=lambda x: (x["input_max_rms_motion_A"], x["order_key"]))),
        ("lowest_target_motion", min(candidates, key=lambda x: (x["target_max_rms_motion_A"], x["order_key"]))),
        ("highest_total_motion", max(candidates, key=lambda x: (x["input_max_rms_motion_A"] + x["target_max_rms_motion_A"], x["order_key"]))),
        ("smallest_atom_count", min(candidates, key=lambda x: (x["atom_count"], x["order_key"]))),
        ("largest_atom_count", max(candidates, key=lambda x: (x["atom_count"], x["order_key"]))),
        ("largest_source_step_span", max(candidates, key=lambda x: (x["frame_max"] - x["frame_min"], x["order_key"]))),
        ("deterministic_midpoint", candidates[len(candidates) // 2]),
    ]
    selected = []
    seen = set()
    for stratum, candidate in proposals:
        if candidate["system_id"] in seen:
            continue
        selected.append({"stratum": stratum, **candidate})
        seen.add(candidate["system_id"])
        if len(selected) == 8:
            break
    if len(selected) < 8:
        for candidate in candidates:
            if candidate["system_id"] not in seen:
                selected.append({"stratum": "deterministic_fill", **candidate})
                seen.add(candidate["system_id"])
            if len(selected) == 8:
                break
    result = {
        "schema": "task598-gate-b-selection/1",
        "source_inventory_sha256": inventory["inventory_sha256"],
        "sample_count": len(selected),
        "samples": selected,
    }
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        output = Path(args.output)
        if output.exists():
            raise FileExistsError("selection output exists; refusing overwrite")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
