#!/usr/bin/env python3
"""Standard create-only Task 418 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.config import INVENTORY_RELATIVE_PATH  # noqa: E402
from src.pipeline.inventory import load_inventory, select_candidates  # noqa: E402
from src.pipeline.pipeline import GoesCrossSpectralPipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=TASK_ROOT / INVENTORY_RELATIVE_PATH)
    parser.add_argument("--raw-root", type=Path, default=TASK_ROOT / "raw_subset")
    parser.add_argument("--output-root", type=Path, default=TASK_ROOT / "validation")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--report", type=Path, default=TASK_ROOT / "reports" / "generation.json")
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    inventory, candidates = load_inventory(args.inventory)
    selected = select_candidates(candidates, args.num_samples)
    result = GoesCrossSpectralPipeline(
        raw_root=args.raw_root, output_root=args.output_root, commit=commit
    ).generate(selected)
    result["source_inventory_digest"] = inventory["inventory_digest"]
    stable_result = {
        **result,
        "samples": [
            {key: value for key, value in sample.items() if key != "status"}
            for sample in result["samples"]
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        existing = json.loads(args.report.read_text(encoding="utf-8"))
        if existing != stable_result:
            raise FileExistsError(f"refusing to overwrite differing report: {args.report}")
    else:
        args.report.write_text(json.dumps(stable_result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("pipeline_commit", "sample_count", "output_bytes")}, indent=2))


if __name__ == "__main__":
    main()
