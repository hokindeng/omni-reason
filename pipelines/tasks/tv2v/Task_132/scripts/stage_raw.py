#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.raw_stager import RawStager  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage the five directly obtainable HazeWorld sources into "
            "Task 132 canonical Raw without Cityscapes or transmission maps"
        )
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument(
        "--raw-prefix",
        default=(
            "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
            "Task_132_outdoor_video_dehazing_data-pipeline/"
        ),
    )
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected_prefix = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_132_outdoor_video_dehazing_data-pipeline/"
    )
    if args.raw_prefix != expected_prefix:
        raise SystemExit(f"raw-prefix must equal {expected_prefix}")
    if not args.apply:
        print(
            json.dumps(
                {
                    "state": "RAW_WRITE_AUTHORITY_REQUIRED",
                    "archive": str(args.archive),
                    "raw_prefix": expected_prefix,
                    "cityscapes_included": False,
                    "transmission_maps_included": False,
                }
            )
        )
        return
    stager = RawStager(
        archive_path=args.archive.resolve(),
        work_root=args.work_root.resolve(),
        profile=args.profile,
        region=args.region,
    )
    print(json.dumps(stager.run(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
