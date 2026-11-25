#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit
from src.pipeline import PipelineConfig, TaskPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Task 439 reference-guided overflow-status RV2V samples"
    )
    parser.add_argument("--raw-dir", type=Path, required=True, help="Local mirror containing water.zip")
    parser.add_argument("--output-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--candidate-indices", type=int, nargs="+")
    args = parser.parse_args()
    commit = resolve_clean_commit(PIPELINE_ROOT.parents[2])
    outputs = TaskPipeline(PipelineConfig(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        pipeline_commit=commit,
        num_samples=args.num_samples,
        candidate_indices=tuple(args.candidate_indices) if args.candidate_indices else None,
    )).run()
    print(f"generated_or_validated={len(outputs)} producing_commit={commit}")


if __name__ == "__main__":
    main()
