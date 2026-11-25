#!/usr/bin/env python3
"""Standard Task 337 generation entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline import Task337Pipeline
from src.pipeline.config import FINAL_PREFIX, VALIDATION_PREFIX_TEMPLATE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--source-ids", nargs="+")
    parser.add_argument("--inventory", type=Path, default=ROOT / "config" / "source_inventory.json")
    parser.add_argument("--source-root", type=Path, default=ROOT / ".cache" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--download-raw", action="store_true")
    parser.add_argument("--stage", choices=("local", "validation", "full"), default="local")
    parser.add_argument("--generation-run-id")
    parser.add_argument("--intended-s3-prefix")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.allow_dirty:
        if not args.pipeline_commit or not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
            raise SystemExit("--allow-dirty requires --pipeline-commit with a full commit SHA")
        if args.stage != "local":
            raise SystemExit("formal Validation/Full does not allow a dirty worktree")
        commit = args.pipeline_commit
    else:
        commit = resolve_clean_commit(REPOSITORY)
    if args.stage == "local":
        if args.generation_run_id or args.intended_s3_prefix:
            raise SystemExit("local stage does not accept formal run/S3 identity")
    else:
        if not args.generation_run_id or not re.fullmatch(r"[0-9a-f]{64}", args.generation_run_id):
            raise SystemExit("formal stage requires a lowercase SHA-256 generation-run-id")
        expected_prefix = (
            VALIDATION_PREFIX_TEMPLATE.format(generation_run_id=args.generation_run_id)
            if args.stage == "validation"
            else FINAL_PREFIX
        )
        if args.intended_s3_prefix != expected_prefix:
            raise SystemExit(f"{args.stage} intended S3 prefix must be {expected_prefix}")
        if args.stage == "full" and (args.num_samples is not None or args.source_ids):
            raise SystemExit("Full requires the complete deterministic inventory")
    pipeline = Task337Pipeline(
        args.inventory,
        args.source_root,
        args.output,
        commit=commit,
        download_raw=args.download_raw,
    )
    if args.stage == "full" and (
        pipeline.inventory.get("schema_version") != "task337-source-inventory/2"
        or pipeline.inventory.get("scope") != "full"
    ):
        raise SystemExit("Full requires an official-archive-bound Task 337 inventory v2")
    result = pipeline.run(args.num_samples, args.source_ids, workers=args.workers)
    result.update(
        {
            "stage": args.stage,
            "generation_run_id": args.generation_run_id,
            "intended_s3_prefix": args.intended_s3_prefix,
            "pipeline_commit": commit,
        }
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
