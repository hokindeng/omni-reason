#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core.base import FULL_COMMIT, resolve_clean_commit  # noqa: E402
from src.pipeline import generate  # noqa: E402


def main() -> None:
    default_raw = Path(os.environ.get("TASK438_RAW_ROOT", ROOT / "work" / "raw"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=default_raw)
    parser.add_argument("--raw-inventory", type=Path)
    parser.add_argument("--raw-summary", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("TASK438_OUTPUT_DIR", ROOT / "work" / "output")),
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--ordinals", help="comma-separated canonical ordinals")
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--skip-raw-validation", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 0:
        parser.error("--num-samples must be non-negative")
    if args.num_samples is not None and args.ordinals:
        parser.error("--num-samples and --ordinals are mutually exclusive")
    if args.skip_raw_validation and not args.allow_dirty:
        parser.error("--skip-raw-validation requires --allow-dirty")

    if args.allow_dirty:
        commit = (
            args.pipeline_commit
            or subprocess.check_output(
                ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True
            ).strip()
        )
        if not FULL_COMMIT.fullmatch(commit):
            parser.error("--pipeline-commit must be a full lowercase SHA")
    else:
        commit = resolve_clean_commit(REPOSITORY)
        if args.pipeline_commit is not None and args.pipeline_commit != commit:
            parser.error("formal --pipeline-commit must equal clean Git HEAD")

    inventory = (
        args.raw_inventory or args.raw_root / "manifests" / "upstream-inventory.jsonl"
    )
    summary = args.raw_summary or args.raw_root / "manifests" / "upstream-summary.json"
    ordinals = (
        [int(value) for value in args.ordinals.split(",")] if args.ordinals else None
    )
    result = generate(
        raw_root=args.raw_root,
        output_root=args.output_dir,
        commit=commit,
        inventory_path=inventory,
        summary_path=summary if summary.is_file() else None,
        num_samples=args.num_samples,
        ordinals=ordinals,
        verify_raw=not args.skip_raw_validation,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
