#!/usr/bin/env python3
"""Freeze the complete deterministic Task_306 procedural candidate census."""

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
from src.generator.scene import construct_scene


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
    layout_digests: set[str] = set()
    for candidate_index in range(config.EXPECTED_FULL_SAMPLES):
        scene = construct_scene(candidate_index)
        layout_digest = canonical_digest(scene.scene_layout_json())
        solution_digest = canonical_digest(scene.solution.as_json())
        if layout_digest in layout_digests:
            raise ValueError("procedural census contains duplicate scene layouts")
        layout_digests.add(layout_digest)
        outcomes[scene.outcome] += 1
        difficulty[
            f"r{scene.requested_reflection_count}-m{scene.mirror_count}-p{scene.angle_precision_degrees:g}"
        ] += 1
        records.append(
            {
                "candidate_index": candidate_index,
                "candidate_id": scene.candidate_id,
                "sample_id": config.sample_id(candidate_index),
                "seed": scene.seed,
                "construction_attempt": scene.construction_attempt,
                "outcome": scene.outcome,
                "reflection_count": scene.requested_reflection_count,
                "mirror_count": scene.mirror_count,
                "angle_precision_degrees": scene.angle_precision_degrees,
                "total_path_length": round(scene.solution.total_length, 9),
                "scene_layout_sha256": layout_digest,
                "ray_solution_sha256": solution_digest,
            }
        )
    expected_outcomes = {"absorber": 1000, "boundary": 1000, "target": 8000}
    if dict(sorted(outcomes.items())) != expected_outcomes:
        raise ValueError("full census outcome distribution drift")
    counts = list(difficulty.values())
    if len(difficulty) != 96 or min(counts) != 100 or max(counts) != 110:
        raise ValueError("full census difficulty-cell distribution drift")
    records_digest = canonical_digest(records)
    return {
        "schema": "task306-procedural-source-inventory/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "candidate_count": len(records),
        "candidate_index_range": [0, config.EXPECTED_FULL_SAMPLES - 1],
        "seed_range": [
            config.SEED_BASE,
            config.SEED_BASE + config.EXPECTED_FULL_SAMPLES - 1,
        ],
        "outcomes": expected_outcomes,
        "negative_count": 2000,
        "negative_fraction": 0.2,
        "difficulty_cell_count": len(difficulty),
        "difficulty_cell_min_count": min(counts),
        "difficulty_cell_max_count": max(counts),
        "candidate_order": "ascending candidate_index; seed = 306000000 + candidate_index",
        "records_sha256": records_digest,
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
