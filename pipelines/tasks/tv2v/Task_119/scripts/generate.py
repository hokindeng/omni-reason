#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TaskPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Carla-RS + BS-RSC Task 119 samples"
    )
    parser.add_argument("--mode", choices=["scenes", "carla-windows"], default="scenes",
                        help="Whole Carla/BS-RSC scenes, or five-frame stride-one Carla windows")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--num-samples", type=int,
        help="Generate/resume the first N candidates in deterministic global order",
    )
    selection.add_argument(
        "--candidate-indices", type=int, nargs="+",
        help="Global candidate indices: scenes start at 1; carla-windows start at 0",
    )
    parser.add_argument(
        "--source-filter",
        help="Optional substring matched against dataset/split/town/scene",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = TaskPipeline(PipelineConfig(
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        num_samples=args.num_samples,
        candidate_indices=tuple(args.candidate_indices) if args.candidate_indices else None,
        source_filter=args.source_filter,
        mode=args.mode,
    )).run()
    print(f"validated {len(outputs)} sample(s)")


if __name__ == "__main__":
    main()
