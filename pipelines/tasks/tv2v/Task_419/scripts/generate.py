#!/usr/bin/env python3
"""Generate canonical Task 419 four-file samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit
from src.pipeline.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-lock", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.allow_dirty:
        head = subprocess.check_output(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        commit = args.pipeline_commit or head
    else:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.pipeline_commit and args.pipeline_commit != commit:
            raise SystemExit("formal --pipeline-commit must equal clean git HEAD")
    result = generate(
        args.source_lock,
        args.confirmation,
        args.raw_manifest,
        args.raw_root,
        args.output,
        commit,
        num_samples=args.num_samples,
        audit_output=args.audit_output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
