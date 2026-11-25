#!/usr/bin/env python3
"""Generate canonical Task 376 four-file samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import RAW_STORE_URI
from src.pipeline.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default=RAW_STORE_URI)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-inventory-sha256", required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--start-utc", action="append")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if sum(value is not None for value in (args.num_samples, args.ordinals, args.start_utc)) > 1:
        parser.error("--num-samples, --ordinals, and --start-utc are mutually exclusive")
    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "status",
            "--porcelain",
            "--untracked-files=all",
        ],
        text=True,
    )
    if not args.allow_dirty and dirty:
        raise SystemExit("formal generation requires a clean worktree")
    head = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if not args.allow_dirty and args.pipeline_commit and args.pipeline_commit != head:
        raise SystemExit("formal --pipeline-commit must equal clean git HEAD")
    commit = args.pipeline_commit or head
    ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    result = generate(
        raw_root=args.raw_root,
        output_root=args.output,
        commit=commit,
        source_inventory_sha256=args.source_inventory_sha256,
        num_samples=args.num_samples,
        ordinals=ordinals,
        start_utcs=args.start_utc,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
