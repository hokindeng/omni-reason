#!/usr/bin/env python3
"""Select the deterministic eight-case Task 297 Gate B risk cohort."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.annotations import load_inventory
from src.pipeline.validation import select_validation_candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory, candidates = load_inventory(args.candidate_inventory)
    result = select_validation_candidates(candidates, inventory["inventory_digest"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"PASS selections={result['selection_count']} "
        f"digest={result['selection_digest']}"
    )


if __name__ == "__main__":
    main()
