#!/usr/bin/env python3
"""Freeze the complete deterministic Task_409 procedural candidate census."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config
from src.generator.generator import write_report
from src.generator.physics import construct_scenario


def canonical_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def build_inventory() -> dict[str, object]:
    records: list[dict[str, object]] = []
    outcomes: Counter[str] = Counter()
    difficulty: Counter[str] = Counter()
    branch_counts: Counter[int] = Counter()
    cells: Counter[str] = Counter()
    scene_digests: set[str] = set()
    for candidate_index in range(config.EXPECTED_FULL_SAMPLES):
        scenario = construct_scenario(candidate_index)
        scene_payload = {
            "geometry": scenario.geometry_json(),
            "initial_branch_heights": scenario.initial_branch_heights,
            "pour_branch_index": scenario.pour_branch_index,
            "pour_stop_frame": scenario.pour_stop_frame,
            "flow_rate": scenario.flow_rate,
            "planned_injected_volume": scenario.planned_injected_volume,
        }
        scene_digest = canonical_digest(scene_payload)
        if scene_digest in scene_digests:
            raise ValueError("procedural census contains duplicate analytical scenes")
        scene_digests.add(scene_digest)
        outcomes[scenario.outcome] += 1
        difficulty[scenario.difficulty] += 1
        branch_counts[scenario.branch_count] += 1
        cells[
            f"b{scenario.branch_count}-{scenario.difficulty}-{scenario.outcome}"
        ] += 1
        records.append(
            {
                "candidate_index": candidate_index,
                "candidate_id": scenario.candidate_id,
                "sample_id": config.sample_id(candidate_index),
                "seed": scenario.seed,
                "branch_count": scenario.branch_count,
                "difficulty": scenario.difficulty,
                "outcome": scenario.outcome,
                "pour_branch_index": scenario.pour_branch_index,
                "spill_branch_index": scenario.spill_branch_index,
                "analytic_final_height": round(
                    scenario.analytic_final_height, 9
                ),
                "analytic_overflow_frame": scenario.analytic_overflow_frame,
                "scene_sha256": scene_digest,
                "trajectory_sha256": canonical_digest(
                    [state.as_json() for state in scenario.trajectory]
                ),
            }
        )
    if dict(sorted(outcomes.items())) != {
        "overflow": config.EXPECTED_OVERFLOW_SAMPLES,
        "retained": config.EXPECTED_RETAINED_SAMPLES,
    }:
        raise ValueError("full census outcome distribution drift")
    if dict(sorted(difficulty.items())) != {
        "easy": 3334,
        "hard": 3333,
        "medium": 3333,
    }:
        raise ValueError("full census difficulty distribution drift")
    if dict(sorted(branch_counts.items())) != {
        2: 2500,
        3: 2500,
        4: 2500,
        5: 2500,
    }:
        raise ValueError("full census branch distribution drift")
    if len(cells) != 24 or sorted(cells.values()) != (
        [125] * 12 + [708] * 8 + [709] * 4
    ):
        raise ValueError("full census cell distribution drift")
    return {
        "schema": "task409-procedural-source-inventory/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "candidate_count": len(records),
        "candidate_index_range": [0, config.EXPECTED_FULL_SAMPLES - 1],
        "seed_range": [
            config.SEED_BASE,
            config.SEED_BASE + config.EXPECTED_FULL_SAMPLES - 1,
        ],
        "outcomes": dict(sorted(outcomes.items())),
        "overflow_fraction": 0.15,
        "difficulties": dict(sorted(difficulty.items())),
        "branch_counts": dict(sorted(branch_counts.items())),
        "difficulty_cells": dict(sorted(cells.items())),
        "candidate_order": "ascending candidate_index; seed = 409000000 + candidate_index",
        "records_sha256": canonical_digest(records),
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = build_inventory()
    write_report(args.output, inventory)
    print(
        json.dumps(
            {key: value for key, value in inventory.items() if key != "records"},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
