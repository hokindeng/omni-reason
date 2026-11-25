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


def git_commit() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def require_clean() -> None:
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"], text=True)
    if status:
        raise SystemExit("formal generation requires a clean worktree")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-tar", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals", help="comma-separated deterministic candidate ordinals for Validation")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true", help="local smoke tests only")
    parser.add_argument("--skip-raw-sha", action="store_true", help="synthetic local smoke tests only")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if not args.allow_dirty:
        require_clean()
    if args.skip_raw_sha and not args.allow_dirty:
        parser.error("--skip-raw-sha requires --allow-dirty")
    commit = args.pipeline_commit or git_commit()
    ordinals = [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    result = generate(
        args.raw_tar,
        args.output_dir,
        commit,
        args.num_samples,
        args.inventory_json,
        verify_raw_sha=not args.skip_raw_sha,
        ordinals=ordinals,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
