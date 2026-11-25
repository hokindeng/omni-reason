#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit
from src.pipeline.pipeline import Task360Pipeline
from src.pipeline.source import SpaceNet7Source


def parse_indices(value: str) -> tuple[int, ...]:
    result = tuple(int(item) for item in value.split(",") if item.strip())
    if not result or len(set(result)) != len(result) or min(result) < 0:
        raise argparse.ArgumentTypeError("indices must be unique non-negative integers")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--num-samples", type=int)
    group.add_argument("--sample-indices", type=parse_indices)
    group.add_argument("--all-samples", action="store_true")
    parser.add_argument("--commit", default="0" * 40)
    parser.add_argument("--raw-inventory-sha256", default="0" * 64)
    parser.add_argument("--raw-inventory-version-id", default="development-unbound")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    if args.formal:
        args.commit = resolve_clean_commit(REPOSITORY_ROOT)
        if args.raw_inventory_sha256 == "0" * 64:
            parser.error("--formal requires a bound --raw-inventory-sha256")
        if args.raw_inventory_version_id == "development-unbound":
            parser.error("--formal requires --raw-inventory-version-id")
    source = SpaceNet7Source(args.dataset_root)
    candidates = source.candidates()
    if args.num_samples is not None:
        if args.num_samples <= 0:
            parser.error("--num-samples must be positive")
        selected = candidates[: args.num_samples]
    elif args.sample_indices is not None:
        if max(args.sample_indices) >= len(candidates):
            parser.error("sample index exceeds candidate count")
        selected = tuple(candidates[index] for index in args.sample_indices)
    else:
        selected = candidates

    pipeline = Task360Pipeline(
        args.output_root,
        commit=args.commit,
        raw_inventory_sha256=args.raw_inventory_sha256,
        raw_inventory_version_id=args.raw_inventory_version_id,
    )
    results = pipeline.generate(selected)
    report = {
        "schema_version": "task-360-generation-report/1",
        "formal": args.formal,
        "commit": args.commit,
        "raw_inventory_sha256": args.raw_inventory_sha256,
        "raw_inventory_version_id": args.raw_inventory_version_id,
        "candidate_count": len(candidates),
        "selected_indices": [candidate.index for candidate in selected],
        "results": results,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
