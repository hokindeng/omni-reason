from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import DEFAULT_SOURCE_PREFIX  # noqa: E402
from src.pipeline.pipeline import OutpaintingPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Task 23 video-outpainting pairs")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--source-prefix", default=DEFAULT_SOURCE_PREFIX)
    parser.add_argument("--candidate-manifest", type=Path,
                        help="JSON candidate manifest; takes precedence over --source-prefix")
    parser.add_argument("--output-dir", type=Path, default=TASK_ROOT / "outputs")
    parser.add_argument("--dataset-name", default="Selfie_Video_Stabilization")
    parser.add_argument("--split", default="train")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--mode", choices=("local", "validation", "full"), default="local")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if min(args.width, args.height, args.fps, args.frames) <= 0:
        parser.error("media dimensions, fps, and frame count must be positive")
    return args


def main() -> None:
    args = parse_args()
    pipeline = OutpaintingPipeline(
        source_prefix=args.source_prefix,
        candidate_manifest=args.candidate_manifest,
        output_dir=args.output_dir,
        repository_root=REPOSITORY_ROOT,
        dataset_name=args.dataset_name,
        split=args.split,
        width=args.width,
        height=args.height,
        fps=args.fps,
        frames=args.frames,
        formal=args.mode != "local",
    )
    print(json.dumps(pipeline.generate(num_samples=args.num_samples), indent=2))


if __name__ == "__main__":
    main()
