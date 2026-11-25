#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task_668 PhysInOne overlay samples")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--gate-b", action="store_true", help="generate the eight frozen review scenes")
    parser.add_argument("--scene-ids", help="comma-separated scene IDs for a deterministic partition")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    selectors = sum(
        bool(value)
        for value in (
            args.num_samples is not None,
            args.gate_b,
            args.scene_ids,
            args.shard_count is not None,
        )
    )
    if selectors > 1:
        parser.error("--num-samples, --gate-b, --scene-ids, and sharding are mutually exclusive")
    if (args.shard_index is None) != (args.shard_count is None):
        parser.error("--shard-index and --shard-count must be supplied together")
    if args.pipeline_commit and not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        parser.error("--pipeline-commit must be a full lowercase SHA")
    dirty = subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"], text=True
    )
    if dirty and not args.allow_dirty:
        raise SystemExit("formal generation requires a clean worktree")
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    if not args.allow_dirty and args.pipeline_commit and args.pipeline_commit != head:
        raise SystemExit("formal --pipeline-commit must equal clean git HEAD")
    commit = args.pipeline_commit or head
    result = generate(
        raw_root=args.raw_root,
        output_root=args.output_dir,
        commit=commit,
        num_samples=args.num_samples,
        gate_b=args.gate_b,
        scene_ids=tuple(value.strip() for value in args.scene_ids.split(",")) if args.scene_ids else None,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
