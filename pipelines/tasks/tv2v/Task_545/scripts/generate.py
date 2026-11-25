#!/usr/bin/env python3
"""Standard Task 545 Gate B/Full generation entry point."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TASK_ROOT.parents[2]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=TASK_ROOT / "generated_samples")
    parser.add_argument("--num-samples", type=int, default=6)
    parser.add_argument("--candidate-indices", help="comma-separated 1-based sorted census indices")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    commit = args.pipeline_commit
    if not commit:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
        commit = proc.stdout.strip()
    indices = None if not args.candidate_indices else [int(x) for x in args.candidate_indices.split(",") if x]
    generate(args.raw_root, args.output_dir, args.num_samples, commit, args.overwrite, indices)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
