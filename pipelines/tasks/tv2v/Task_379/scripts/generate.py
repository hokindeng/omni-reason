#!/usr/bin/env python3
"""Standard Task 379 generation entry point."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import Task379Pipeline  # noqa: E402
from src.pipeline.source import SEN12MSTestSource  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals", help="comma-separated exact candidate ordinals")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--allow-partial-raw", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.allow_dirty:
        commit = (
            args.pipeline_commit
            or subprocess.check_output(
                ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], text=True
            ).strip()
        )
    else:
        commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.pipeline_commit and args.pipeline_commit != commit:
            parser.error("--pipeline-commit must equal clean repository HEAD")
    ordinals = (
        tuple(int(value) for value in args.ordinals.split(","))
        if args.ordinals
        else None
    )
    source = SEN12MSTestSource(args.raw_root, allow_partial=args.allow_partial_raw)
    pipeline = Task379Pipeline(source=source, output_root=args.output, commit=commit)
    result = pipeline.generate(num_samples=args.num_samples, ordinals=ordinals)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
