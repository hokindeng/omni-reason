#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-sharp-zip", type=Path, required=True)
    parser.add_argument("--train-sharp-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--skip-raw-sha", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.skip_raw_sha and not args.allow_dirty:
        parser.error("--skip-raw-sha requires --allow-dirty")
    if not args.allow_dirty and subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"], text=True):
        raise SystemExit("formal generation requires a clean worktree")
    commit = args.pipeline_commit or subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    result = generate({"val": args.val_sharp_zip, "train": args.train_sharp_zip}, args.output_dir, commit, args.num_samples, ordinals, args.inventory_json, not args.skip_raw_sha)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
