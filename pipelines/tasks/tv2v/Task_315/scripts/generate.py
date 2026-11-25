#!/usr/bin/env python3
"""Standard Task 315 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit
from src.pipeline import Task315Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--num-samples",
        type=int,
        help="Number of source clips; each source emits front/back 81-frame samples.",
    )
    group.add_argument(
        "--clip-ids",
        type=int,
        nargs="+",
        help="Explicit frozen clip IDs for bounded local source inspection only.",
    )
    parser.add_argument("--source-root", type=Path, default=Path("/data/task315/raw"))
    parser.add_argument("--output", type=Path, default=Path("/data/task315/output"))
    parser.add_argument(
        "--inventory",
        type=Path,
        default=(TASK_ROOT / "config" / "candidate_inventory.json"),
        help="Complete census produced by build_inventory.py.",
    )
    args = parser.parse_args()
    inventory = args.inventory if args.inventory.is_file() else None
    if args.clip_ids is None and inventory is None:
        parser.error(
            "formal first-N/full generation requires config/candidate_inventory.json"
        )
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    result = Task315Pipeline(
        args.source_root,
        args.output,
        commit,
        inventory=inventory,
    ).run(num_samples=args.num_samples, clip_ids=args.clip_ids)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
