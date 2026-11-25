#!/usr/bin/env python3
"""Task 48 formal census and deterministic generation CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline.production import census, generate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Task 48 canonical V2V samples.")
    parser.add_argument("--rehab-segmentation", required=True, type=Path)
    parser.add_argument("--rehab-video-root", required=True, type=Path)
    parser.add_argument("--rehab-pose-root", required=True, type=Path)
    parser.add_argument("--execheck-root", required=True, type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--census-output", type=Path)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--sample-indexes", help="comma-separated zero-based census indexes")
    parser.add_argument("--expected-total", type=int)
    args = parser.parse_args()

    candidates, report = census(
        args.rehab_segmentation.resolve(), args.rehab_video_root.resolve(),
        args.rehab_pose_root.resolve(), args.execheck_root.resolve(),
    )
    if args.expected_total is not None and len(candidates) != args.expected_total:
        raise SystemExit(f"expected {args.expected_total} eligible samples, got {len(candidates)}")
    if args.census_output:
        if args.census_output.exists():
            raise FileExistsError(f"refusing to overwrite census: {args.census_output}")
        args.census_output.parent.mkdir(parents=True, exist_ok=True)
        args.census_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_root is None:
        print(json.dumps(report, indent=2))
        return
    if args.sample_indexes and args.num_samples is not None:
        parser.error("use only one of --sample-indexes and --num-samples")
    if args.sample_indexes:
        indexes = [int(value) for value in args.sample_indexes.split(",") if value.strip()]
    else:
        count = len(candidates) if args.num_samples is None else args.num_samples
        if count < 1:
            parser.error("--num-samples must be positive")
        indexes = list(range(min(count, len(candidates))))
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    result = generate(candidates, args.output_root.resolve(), commit, indexes)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
