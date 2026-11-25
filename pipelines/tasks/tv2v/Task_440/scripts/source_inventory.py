#!/usr/bin/env python3
"""Freeze the complete deterministic Task_440 procedural candidate census."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402
from src.generator.generator import write_report  # noqa: E402


def canonical_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def build_inventory() -> dict[str, object]:
    records: list[dict[str, object]] = []
    materials: Counter[str] = Counter()
    load_types: Counter[str] = Counter()
    intensities: Counter[str] = Counter()
    material_load_cells: Counter[str] = Counter()
    for index in range(config.EXPECTED_FULL_SAMPLES):
        item = config.candidate(index)
        record = {
            "candidate_index": item.index,
            "candidate_id": item.candidate_id,
            "sample_id": config.sample_id(index),
            "source_uri": f"generator://{config.TASK_ID}/{item.candidate_id}",
            **item.optional(),
        }
        materials[item.material] += 1
        load_types[item.load_type] += 1
        intensities[item.intensity] += 1
        material_load_cells[f"{item.material}|{item.load_type}"] += 1
        records.append(record)

    if dict(sorted(materials.items())) != {name: 1024 for name in config.MATERIALS}:
        raise ValueError("material distribution drift")
    if dict(sorted(load_types.items())) != {name: 1024 for name in config.LOAD_TYPES}:
        raise ValueError("load distribution drift")
    if set(material_load_cells.values()) != {256} or len(material_load_cells) != 16:
        raise ValueError("material/load cell distribution drift")
    if sum(intensities.values()) != config.EXPECTED_FULL_SAMPLES:
        raise ValueError("intensity distribution drift")

    return {
        "schema": "task440-procedural-source-inventory/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "candidate_count": len(records),
        "candidate_index_range": [0, config.EXPECTED_FULL_SAMPLES - 1],
        "seed_range": [
            config.SEED_BASE,
            config.SEED_BASE + config.EXPECTED_FULL_SAMPLES - 1,
        ],
        "materials": dict(sorted(materials.items())),
        "load_types": dict(sorted(load_types.items())),
        "intensities": dict(sorted(intensities.items())),
        "material_load_cells": dict(sorted(material_load_cells.items())),
        "candidate_order": (
            "ascending candidate_index; seed = 440000000 + candidate_index; "
            "material varies fastest, then load, then intensity by 16-candidate blocks"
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
