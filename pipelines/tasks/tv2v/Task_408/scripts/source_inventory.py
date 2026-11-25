#!/usr/bin/env python3
"""Freeze the complete deterministic Task_408 procedural candidate census."""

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
    primary: Counter[str] = Counter()
    difficulty: Counter[str] = Counter()
    shapes: Counter[str] = Counter()
    liquids: Counter[str] = Counter()
    object_outcomes: Counter[str] = Counter()
    cells: Counter[str] = Counter()
    scene_digests: set[str] = set()
    for candidate_index in range(config.EXPECTED_FULL_SAMPLES):
        scene = construct_scene(candidate_index)
        scene_payload = scene.optional_json()
        scene_digest = canonical_digest(scene_payload)
        if scene_digest in scene_digests:
            raise ValueError("procedural census contains duplicate analytical scenes")
        scene_digests.add(scene_digest)
        primary[scene.primary_outcome] += 1
        difficulty[scene.difficulty] += 1
        shapes[scene.shape_kind] += 1
        liquids[scene.liquid.key] += 1
        object_outcomes.update(item.outcome for item in scene.objects)
        cell = (
            f"{scene.primary_outcome}|{scene.difficulty}|"
            f"{scene.shape_kind}|{scene.liquid.key}"
        )
        cells[cell] += 1
        records.append(
            {
                "candidate_index": candidate_index,
                "candidate_id": scene.candidate_id,
                "sample_id": config.sample_id(candidate_index),
                "seed": scene.seed,
                "primary_outcome": scene.primary_outcome,
                "difficulty": scene.difficulty,
                "shape": scene.shape_kind,
                "liquid": scene.liquid.key,
                "object_outcomes": [item.outcome for item in scene.objects],
                "object_materials": [item.material.key for item in scene.objects],
                "density_ratios": [
                    round(item.density_ratio, 9) for item in scene.objects
                ],
                "final_surface_y_px": round(scene.final_surface_y, 9),
                "level_rise_px": round(
                    scene.initial_surface_y - scene.final_surface_y, 9
                ),
                "scene_sha256": scene_digest,
            }
        )
    if dict(sorted(primary.items())) != dict(
        sorted(config.EXPECTED_PRIMARY_COUNTS.items())
    ):
        raise ValueError("primary distribution drift")
    if dict(sorted(difficulty.items())) != dict(
        sorted(config.EXPECTED_DIFFICULTY_COUNTS.items())
    ):
        raise ValueError("difficulty distribution drift")
    if dict(sorted(shapes.items())) != dict(
        sorted(config.EXPECTED_SHAPE_COUNTS.items())
    ):
        raise ValueError("shape distribution drift")
    if dict(sorted(liquids.items())) != dict(
        sorted(config.EXPECTED_LIQUID_COUNTS.items())
    ):
        raise ValueError("liquid distribution drift")
    if dict(sorted(object_outcomes.items())) != dict(
        sorted(config.EXPECTED_OBJECT_OUTCOME_COUNTS.items())
    ):
        raise ValueError("object outcome distribution drift")
    cell_frequencies = Counter(cells.values())
    if len(cells) != config.STRATIFICATION_PERIOD or dict(cell_frequencies) != (
        config.EXPECTED_CELL_FREQUENCIES
    ):
        raise ValueError("factorial cell distribution drift")
    return {
        "schema": "task408-procedural-source-inventory/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "candidate_count": len(records),
        "candidate_index_range": [0, config.EXPECTED_FULL_SAMPLES - 1],
        "seed_range": [
            config.SEED_BASE,
            config.SEED_BASE + config.EXPECTED_FULL_SAMPLES - 1,
        ],
        "primary_outcomes": dict(sorted(primary.items())),
        "difficulties": dict(sorted(difficulty.items())),
        "shapes": dict(sorted(shapes.items())),
        "liquids": dict(sorted(liquids.items())),
        "object_outcomes": dict(sorted(object_outcomes.items())),
        "factorial_cell_count": len(cells),
        "factorial_cell_frequency_counts": {
            str(repetitions): cell_count
            for repetitions, cell_count in sorted(cell_frequencies.items())
        },
        "candidate_order": (
            "ascending candidate_index; seed = 408000000 + candidate_index; "
            "indices 0..1079 preserve v0.1.0 cells; extension cell offset = "
            "(5 * ((candidate_index - 1080) mod 108) + 4) mod 108"
        ),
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
