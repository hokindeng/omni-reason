#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit
from src.pipeline import PipelineConfig, TaskPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Task 120 V2V samples")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int, help="Generate/validate the first N candidates")
    selection.add_argument(
        "--candidate-indices", type=int, nargs="+",
        help="Generate/validate selected one-based global candidate indices",
    )
    parser.add_argument("--source-filter", help="Substring matched against render-pass/sequence")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_commit = resolve_clean_commit(PIPELINE_ROOT.parents[2])
    outputs = TaskPipeline(
        PipelineConfig(
            dataset_root=args.dataset_root,
            output_root=args.output_root,
            pipeline_commit=pipeline_commit,
            num_samples=args.num_samples,
            candidate_indices=tuple(args.candidate_indices) if args.candidate_indices else None,
            source_filter=args.source_filter,
        )
    ).run()
    print(f"generated {len(outputs)} sample(s)")


if __name__ == "__main__":
    main()
