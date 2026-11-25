#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import gate_b_pairs, generate


def parse_pairs(value: str) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for item in value.split(","):
        image_index, question_id = item.split(":", 1)
        result.append((int(image_index), int(question_id)))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--gate-b-preview", action="store_true")
    selection.add_argument("--pairs", help="comma-separated image_index:question_id pairs")
    selection.add_argument("--num-samples", type=int)
    parser.add_argument("--start-ordinal", type=int, default=0)
    parser.add_argument("--raw-manifest", type=Path)
    parser.add_argument("--pipeline-commit")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.start_ordinal < 0:
        parser.error("--start-ordinal must be non-negative")
    if not args.allow_dirty and args.raw_manifest is None:
        parser.error("formal generation requires --raw-manifest")
    dirty = subprocess.check_output(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=all"],
        text=True,
    )
    if not args.allow_dirty and dirty:
        raise SystemExit("formal generation requires a clean worktree")
    head = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if not args.allow_dirty and args.pipeline_commit and args.pipeline_commit != head:
        raise SystemExit("formal --pipeline-commit must equal clean git HEAD")
    requested = gate_b_pairs() if args.gate_b_preview else parse_pairs(args.pairs) if args.pairs else None
    result = generate(
        raw_root=args.raw_root,
        output_root=args.output_dir,
        commit=args.pipeline_commit or head,
        split=args.split,
        requested_pairs=requested,
        num_samples=args.num_samples,
        raw_manifest=args.raw_manifest,
        start_ordinal=args.start_ordinal,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
