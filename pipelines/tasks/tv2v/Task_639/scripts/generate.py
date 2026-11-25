#!/usr/bin/env python3
"""Standard Task 639 generation entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit
from src.pipeline.pipeline import (
    PointTrajectoryPipeline,
    summarize_candidates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--selection-file", type=Path)
    parser.add_argument(
        "--raw-s3-uri",
        default="s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_639_first_frame_query_point_trajectory_visualization_data-pipeline/pointodyssey-v1.2",
    )
    parser.add_argument("--pipeline-commit", help="non-formal local smoke only")
    parser.add_argument("--formal", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        raise SystemExit("--num-samples must be positive")
    if args.formal:
        if args.pipeline_commit:
            raise SystemExit(
                "--formal derives the exact clean commit; do not pass --pipeline-commit"
            )
        commit = resolve_clean_commit(REPOSITORY_ROOT)
    else:
        commit = args.pipeline_commit or "0" * 40
    pipeline = PointTrajectoryPipeline(
        raw_root=args.raw_root,
        output_root=args.output_dir,
        pipeline_commit=commit,
        raw_s3_uri=args.raw_s3_uri,
        split=args.split,
    )
    rows = pipeline.candidates(args.selection_file)
    if args.num_samples is not None:
        rows = rows[: args.num_samples]
    print(
        json.dumps(
            {"plan": summarize_candidates(rows), "pipeline_commit": commit},
            sort_keys=True,
        )
    )
    result = pipeline.generate(rows)
    print(json.dumps({"result": result}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
