#!/usr/bin/env python3
"""Generate deterministic MOVi-A-only Task 64 samples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit
from src.pipeline import PipelineConfig, TaskPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preflight and generate canonical Task 64 MOVi-A samples"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Local TFDS movi_a/128x128/1.0.0 directory",
    )
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PIPELINE_ROOT / "output" / "task64_preflight.json",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run the complete deterministic eligibility scan and write only the manifest",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--num-samples",
        type=int,
        help="Generate/resume the first N eligible samples in canonical order",
    )
    selection.add_argument(
        "--candidate-indices",
        type=int,
        nargs="+",
        help="Generate/resume selected zero-based eligible output indices",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_commit = (
        None if args.preflight_only else resolve_clean_commit(REPOSITORY_ROOT)
    )
    pipeline = TaskPipeline(
        PipelineConfig(
            dataset_root=args.dataset_root,
            output_root=args.output_root,
            manifest_path=args.manifest,
            num_samples=args.num_samples,
            candidate_indices=(
                tuple(args.candidate_indices)
                if args.candidate_indices is not None
                else None
            ),
            preflight_only=args.preflight_only,
            pipeline_commit=pipeline_commit,
        )
    )
    if args.preflight_only:
        pipeline.preflight()
        print(f"wrote deterministic preflight manifest: {args.manifest}")
        return
    outputs = pipeline.generate()
    print(f"validated {len(outputs)} canonical sample(s)")


if __name__ == "__main__":
    main()
