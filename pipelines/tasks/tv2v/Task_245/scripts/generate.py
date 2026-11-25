#!/usr/bin/env python3
"""Generate canonical Task 245 four-file samples."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    dirty = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain", "--untracked-files=all"],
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
        args.candidates,
        args.raw_inventory,
        args.raw_root,
        args.output,
        commit,
        num_samples=args.num_samples,
        ordinals=ordinals,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
