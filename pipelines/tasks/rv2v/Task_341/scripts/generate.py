#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.sample import resolve_clean_commit, re_full_commit
from src.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate canonical Task 341 DROID RV2V samples")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--raw-timestamp-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--ordinals", help="comma-separated zero-based frozen plan ordinals")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    repository_root = ROOT.parents[2]
    if args.allow_dirty:
        if not args.pipeline_commit or not re_full_commit(args.pipeline_commit):
            parser.error("--allow-dirty requires a full lowercase --pipeline-commit")
        commit = args.pipeline_commit
    else:
        commit = resolve_clean_commit(repository_root)
        if args.pipeline_commit and args.pipeline_commit != commit:
            parser.error("--pipeline-commit differs from clean HEAD")
    ordinals = None
    if args.ordinals:
        try:
            ordinals = [int(value) for value in args.ordinals.split(",")]
        except ValueError as error:
            parser.error(f"invalid --ordinals: {error}")
    result = generate(
        args.raw_root, args.raw_timestamp_root, args.output_dir, commit, ROOT, ordinals
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
