#!/usr/bin/env python3
"""Re-audit existing Task 254 samples against the exact Raw RGB-D frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import (
    catalog,
    load_inventory,
    select_candidates,
)
from src.pipeline.sample_io import validate_sample_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--candidate-indices", type=int, nargs="+")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    inventory = load_inventory(args.inventory)
    population = catalog(inventory, raw_root=args.raw_root)
    selected = select_candidates(
        population,
        num_samples=None,
        candidate_indices=args.candidate_indices,
    )
    results = [
        validate_sample_dir(
            args.sample_root / candidate.sample_id,
            candidate=candidate,
            expected_commit=args.expected_commit,
            verify_raw=True,
        )
        for candidate in selected
    ]
    report = {
        "schema": "task254-sample-audit/1",
        "expected_commit": args.expected_commit,
        "inventory_digest": inventory["inventory_digest"],
        "sample_count": len(results),
        "results": results,
        "valid": True,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"sample_count": len(results), "valid": True}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
