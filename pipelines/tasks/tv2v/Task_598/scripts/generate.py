#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import FULL_COMMIT, resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Task_598 V2V samples")
    parser.add_argument(
        "--database",
        default=str(TASK_ROOT / "work" / "oc20_val_id.sqlite3"),
    )
    parser.add_argument(
        "--inventory",
        default=str(TASK_ROOT / "work" / "inventory.json"),
    )
    parser.add_argument("--output-dir", default=str(TASK_ROOT / "output"))
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--selection")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty-smoke", action="store_true")
    args = parser.parse_args()
    if args.pipeline_commit is None:
        pipeline_commit = resolve_clean_commit(REPOSITORY_ROOT)
    else:
        if not args.allow_dirty_smoke:
            raise ValueError("explicit --pipeline-commit is limited to --allow-dirty-smoke")
        if not FULL_COMMIT.fullmatch(args.pipeline_commit):
            raise ValueError("--pipeline-commit must be a full lowercase commit SHA")
        pipeline_commit = args.pipeline_commit
    result = run(
        database=args.database,
        inventory_path=args.inventory,
        output_dir=args.output_dir,
        pipeline_commit=pipeline_commit,
        num_samples=args.num_samples,
        selection_path=args.selection,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
