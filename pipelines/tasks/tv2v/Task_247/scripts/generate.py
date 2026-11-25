#!/usr/bin/env python3
"""Generate Task 247 validation samples from a frozen Raw directory."""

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
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    dirty = subprocess.check_output(["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty and not args.allow_dirty:
        raise SystemExit("formal generation requires a clean tracked worktree")
    head = subprocess.check_output(["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], text=True).strip()
    if args.pipeline_commit and args.pipeline_commit != head and not args.allow_dirty:
        raise SystemExit("formal --pipeline-commit must equal clean git HEAD")
    print(json.dumps(generate(args.raw_root, args.output, args.pipeline_commit or head), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
