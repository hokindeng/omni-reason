#!/usr/bin/env python3
"""Transform the complete Task 421 LeHome inventory into Task 422 candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.inventory import build_inventory, select_gate_b


def write_create_only(path: Path, value: object) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task421-inventory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gate-b-selection", required=True, type=Path)
    args = parser.parse_args()
    source = json.loads(args.task421_inventory.read_text(encoding="utf-8"))
    inventory = build_inventory(source)
    selected = select_gate_b(inventory)
    write_create_only(args.output, inventory)
    write_create_only(
        args.gate_b_selection,
        {
            "schema_version": "task422-gate-b-selection/1",
            "inventory_sha256": inventory["inventory_sha256"],
            "selection_rule": "four garment strata x both cross-wrist directions; stratum midpoint",
            "sample_count": len(selected),
            "samples": selected,
        },
    )
    print(json.dumps({"candidates": len(inventory["candidates"]), "gate_b": len(selected)}))


if __name__ == "__main__":
    main()
