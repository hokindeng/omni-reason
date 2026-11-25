#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import FireSmokePipeline, PipelineConfig


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Task 83 HPWREN smoke-evolution pairs")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--source-archive", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--raw-s3-uri")
    parser.add_argument("--num-samples", type=positive_int,
                        help="Process only the first N deterministic candidates")
    parser.add_argument("--decision-manifest", type=Path)
    parser.add_argument("--decision-log", type=Path)
    parser.add_argument("--publish-stage", choices=("local", "gate-b", "final"), default="local")
    parser.add_argument("--pr-number", type=positive_int)
    parser.add_argument("--head-sha")
    parser.add_argument("--merged-gate-b-sha")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig()
    values = {
        "raw_root": args.raw_root,
        "source_archives": args.source_archive,
        "output_root": args.output_root,
        "raw_s3_uri": args.raw_s3_uri,
        "num_samples": args.num_samples,
        "decision_manifest": args.decision_manifest,
        "decision_log": args.decision_log,
        "publish_stage": args.publish_stage,
        "pr_number": args.pr_number,
        "head_sha": args.head_sha,
        "merged_gate_b_sha": args.merged_gate_b_sha,
    }
    outputs = FireSmokePipeline(config, {key: value for key, value in values.items()
                                         if value is not None}).run()
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
