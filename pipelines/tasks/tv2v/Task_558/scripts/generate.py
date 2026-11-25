#!/usr/bin/env python3
"""Standard MIDV-500 entry point for representative Validation and Full generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from full_pipeline import generate


def main() -> None:
    task_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-catalog", type=Path, default=task_root / "source_archives.json")
    parser.add_argument("--source-inventory", type=Path, required=True,
                        help="Verified 50-archive Raw inventory downloaded from its versioned S3 object")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path,
                        help="Optional local Raw mirror; every archive still must match inventory SHA-256 and byte count")
    parser.add_argument("--pipeline-commit", required=True,
                        help="Full 40-character commit SHA of the producing implementation")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample-indices", help="Comma-separated stable ordinals, 1..500, for Validation")
    selection.add_argument("--first-n", type=int, help="First N stable ordinals, for deterministic smoke runs")
    parser.add_argument("--resume", action="store_true", help="Verify and reuse existing identical samples")
    parser.add_argument("--report", type=Path, help="Write machine-readable generation report")
    args = parser.parse_args()
    if args.report and args.report.exists():
        raise FileExistsError(f"refusing to overwrite generation report: {args.report}")

    report = generate(
        catalog=args.source_catalog, inventory_path=args.source_inventory,
        output_root=args.output_root, cache_dir=args.cache_dir,
        archive_dir=args.archive_dir, commit=args.pipeline_commit,
        indices=args.sample_indices, first_n=args.first_n, resume=args.resume,
    )
    serialized = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
