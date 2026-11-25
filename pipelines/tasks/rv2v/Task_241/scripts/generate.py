#!/usr/bin/env python3
"""Generate bounded Task 241 RV2V samples or an explicitly authorized clean Full."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate
from src.pipeline.full import load_full_manifest, sha256_file


def parse_pairs(value: str) -> list[tuple[str, int]]:
    return [
        (item.rsplit(":", 1)[0], int(item.rsplit(":", 1)[1]))
        for item in value.split(",")
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split", default="train")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--gate-b-preview", action="store_true")
    selection.add_argument("--pairs")
    selection.add_argument("--full", action="store_true")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--full-manifest", type=Path)
    parser.add_argument("--range-start", type=int)
    parser.add_argument("--range-end", type=int)
    parser.add_argument("--receipt-output", type=Path)
    parser.add_argument("--raw-manifest", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty-local-pilot", action="store_true")
    args = parser.parse_args()

    dirty = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    head = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if args.full and args.allow_dirty_local_pilot:
        parser.error("Full generation cannot use the dirty local-pilot exception")
    if args.full and args.full_manifest is None:
        parser.error("Full generation requires --full-manifest")
    if not args.full and (args.full_manifest or args.range_start is not None or args.range_end is not None):
        parser.error("Full manifest/range options require --full")
    if args.full and args.num_samples is not None:
        parser.error("formal Full ranges use --range-start/--range-end, not --num-samples")
    if not args.allow_dirty_local_pilot:
        if args.raw_manifest is None:
            parser.error("formal generation requires --raw-manifest")
        if dirty:
            raise SystemExit("formal generation requires a clean exact worktree")
        if args.pipeline_commit and args.pipeline_commit != head:
            raise SystemExit("formal --pipeline-commit must equal clean git HEAD")
    full_manifest = load_full_manifest(args.full_manifest) if args.full_manifest else None
    result = generate(
        raw_root=args.raw_root,
        output_root=args.output_dir,
        commit=args.pipeline_commit or head,
        split=args.split,
        requested_pairs=parse_pairs(args.pairs) if args.pairs else None,
        raw_manifest=args.raw_manifest,
        full=args.full,
        gate_b_preview=args.gate_b_preview,
        num_samples=args.num_samples,
        full_manifest=full_manifest,
        range_start=args.range_start,
        range_end=args.range_end,
    )
    if args.full_manifest:
        result["schema"] = "rv2v-task241-full-generation/1"
        result["producing_commit"] = args.pipeline_commit or head
        result["full_manifest_sha256"] = sha256_file(args.full_manifest)
    if args.receipt_output:
        if args.receipt_output.exists():
            raise FileExistsError(args.receipt_output)
        args.receipt_output.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
