#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402
from src.pipeline.config import RAW_ARCHIVE_URI  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Task 644 V2V samples")
    parser.add_argument(
        "--dataset-root",
        default=RAW_ARCHIVE_URI,
        help="MPI-Sintel-complete.zip path, extracted root, or immutable Raw S3 URI",
    )
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int, help="Generate/validate first N candidates")
    selection.add_argument(
        "--candidate-indices",
        type=int,
        nargs="+",
        help="Generate/validate selected one-based global candidate indices",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commit = resolve_clean_commit(PIPELINE_ROOT.parents[2])
    outputs = TaskPipeline(
        PipelineConfig(
            dataset_root=args.dataset_root,
            output_root=args.output_root,
            pipeline_commit=commit,
            num_samples=args.num_samples,
            candidate_indices=tuple(args.candidate_indices) if args.candidate_indices else None,
        )
    ).run()
    print(f"generated_or_validated={len(outputs)}")


if __name__ == "__main__":
    main()
