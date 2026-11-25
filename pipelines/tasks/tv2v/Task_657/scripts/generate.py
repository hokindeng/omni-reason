#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(os.environ.get("TV2V_SOURCE_DIR", "raw")),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("TV2V_OUTPUT_DIR", "output")),
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.allow_dirty and not args.pipeline_commit:
        parser.error("--allow-dirty requires --pipeline-commit")
    if args.pipeline_commit:
        commit = args.pipeline_commit
    else:
        status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"], text=True)
        if status and not args.allow_dirty:
            raise SystemExit("formal generation requires a clean worktree")
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    result = generate(args.source_dir, args.output_dir, commit, args.num_samples, ordinals, args.inventory_json)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
