#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import generate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--raw-seen-archive", type=Path)
    parser.add_argument("--raw-unseen-archive", type=Path)
    parser.add_argument("--source-census", type=Path)
    parser.add_argument("--deformation-census", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(32, os.cpu_count() or 1)),
        help=(
            "candidate workers; results are always reduced in source-ordinal "
            "order (default: detected CPU count, capped at 32)"
        ),
    )
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.allow_dirty:
        if not args.pipeline_commit:
            parser.error("--allow-dirty requires --pipeline-commit")
        commit = args.pipeline_commit
    else:
        commit = resolve_clean_commit(ROOT.parents[2])
        if args.pipeline_commit and args.pipeline_commit != commit:
            parser.error("--pipeline-commit differs from clean HEAD")
    ordinals = (
        [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    )
    result = generate(
        output_root=args.output_dir,
        commit=commit,
        num_samples=args.num_samples,
        ordinals=ordinals,
        raw_seen_archive=args.raw_seen_archive,
        raw_unseen_archive=args.raw_unseen_archive,
        source_census=args.source_census,
        deformation_census=args.deformation_census,
        inventory_json=args.inventory_json,
        jobs=args.jobs,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
