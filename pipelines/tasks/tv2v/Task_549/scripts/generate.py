#!/usr/bin/env python3
"""Canonical Task 549 generation entry point."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit, validate_metadata_set  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    generate,
    generate_from_archives,
    inventory,
)


def positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--video-archive", type=Path, action="append")
    parser.add_argument("--annotations-archive", type=Path)
    parser.add_argument("--sequence")
    parser.add_argument("--generation-commit", help="Exact commit for an immutable source bundle.")
    parser.add_argument("--num-samples", type=positive)
    parser.add_argument("--all-samples", action="store_true")
    parser.add_argument(
        "--representative",
        action="store_true",
        help="Select split- and temporal-stratified samples from the full candidate ledger.",
    )
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    archive_mode = args.video_archive or args.annotations_archive
    if archive_mode and (not args.video_archive or not args.annotations_archive):
        parser.error("archive mode requires --video-archive and --annotations-archive")
    if not args.audit_only and not args.all_samples and args.num_samples is None:
        parser.error("choose --num-samples N or --all-samples")
    if args.representative and args.all_samples:
        parser.error("--representative requires --num-samples and cannot use --all-samples")
    if args.representative and (
        args.num_samples is None or args.num_samples < 3 or args.num_samples % 3
    ):
        parser.error("--representative requires --num-samples as a positive multiple of 3")
    if args.audit_only and archive_mode:
        parser.error("--audit-only requires an extracted --raw-root")
    if args.audit_only and (args.all_samples or args.num_samples is not None):
        parser.error("--audit-only cannot be combined with generation selection")
    return args


def main() -> int:
    args = parse_args()
    raw_root = args.raw_root.resolve()
    output_root = args.output_root.resolve()
    archive_mode = bool(args.video_archive)
    plan = None if archive_mode else inventory(raw_root, args.split)
    if args.audit_only:
        result = {"status": "SOURCE_INVENTORY_PASS", "inventory": {
            key: value for key, value in plan.items() if key != "candidates"
        }}
    else:
        if args.generation_commit:
            if not re.fullmatch(r"[0-9a-f]{40}", args.generation_commit):
                raise ValueError("--generation-commit must be a full lowercase SHA")
            commit = args.generation_commit
        else:
            commit = resolve_clean_commit(REPOSITORY)
        if archive_mode:
            result = {
                "inventory": {
                    "dataset": "MOTSynth",
                    "window_frames": 81,
                    "stride": 81,
                    "selection": (
                        "split- and temporal-stratified representatives from the full "
                        "candidate ledger"
                        if args.representative
                        else "archive order, sequence order, non-overlapping windows"
                    ),
                },
                "results": generate_from_archives(
                    args.video_archive,
                    args.annotations_archive,
                    output_root,
                    args.num_samples if not args.all_samples else None,
                    commit,
                    args.sequence,
                    "representative" if args.representative else "ordered",
                ),
            }
        else:
            result = generate(
                raw_root,
                output_root,
                None if args.all_samples else args.num_samples,
                args.split,
                commit,
                "representative" if args.representative else "ordered",
            )
        metadata_paths = [
            path for path in output_root.glob("*/metadata.json")
            if path.is_file()
        ]
        if metadata_paths:
            result["metadata_audit"] = validate_metadata_set(
                metadata_paths, expected_commit=commit
            )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
