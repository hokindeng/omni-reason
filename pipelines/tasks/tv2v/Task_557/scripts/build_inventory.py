#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.inventory import build_inventory, select_gate_b  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate-b-selection", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.gate_b_selection.exists():
        raise FileExistsError("refusing to overwrite inventory or Gate B selection")
    inventory = build_inventory(args.source_root, json.loads(args.raw_manifest.read_text()))
    selection = {
        "schema_version": "task557-gate-b-selection/1",
        "inventory_sha256": inventory["inventory_sha256"],
        "sample_count": 8,
        "samples": select_gate_b(inventory),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    args.gate_b_selection.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "publisher_sequences": inventory["publisher_sequence_count"],
                "candidates": inventory["candidate_count"],
            }
        )
    )


if __name__ == "__main__":
    main()
