#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core import resolve_clean_commit
from src.pipeline import PipelineConfig, TaskPipeline


def positive(value: str) -> int:
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def indices(value: str) -> tuple[int, ...]:
    result = tuple(sorted(int(item) for item in value.split(",")))
    if not result or min(result) < 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("must be unique non-negative indices")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 164 VDmoire video pairs"
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Extracted Data_v2 root containing iphone/ and tcl/",
    )
    parser.add_argument("--output-root", type=Path, default=ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive)
    selection.add_argument("--sample-indices", type=indices)
    parser.add_argument("--expected-commit")
    parser.add_argument(
        "--stage", choices=("local", "validation", "full"), default="local"
    )
    parser.add_argument("--generation-run-id")
    parser.add_argument("--s3-prefix")
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    args = parser.parse_args()
    if args.stage == "local":
        if args.generation_run_id or args.s3_prefix:
            raise SystemExit(
                "local stage does not accept generation-run-id or s3-prefix"
            )
    else:
        if not args.generation_run_id or not re.fullmatch(
            r"[0-9a-f]{64}", args.generation_run_id
        ):
            raise SystemExit(
                "formal stage requires a lowercase SHA-256 generation-run-id"
            )
        if not args.s3_prefix:
            raise SystemExit("formal stage requires s3-prefix")
        if args.stage == "validation":
            expected = (
                "s3://__OMNI_TV2V_BUCKET__/validation/"
                "Task_164_screen_video_moire_removal/runs/"
                f"{args.generation_run_id}/gate-b/"
            )
            if args.s3_prefix != expected or args.sample_indices is None:
                raise SystemExit(
                    f"Validation requires explicit sample-indices and prefix {expected}"
                )
        else:
            expected = (
                "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_164_screen_video_moire_removal/"
            )
            if (
                args.s3_prefix != expected
                or args.num_samples is not None
                or args.sample_indices is not None
            ):
                raise SystemExit(
                    f"Full requires the complete inventory and prefix {expected}"
                )
    commit = resolve_clean_commit(REPOSITORY)
    if args.expected_commit and args.expected_commit != commit:
        raise SystemExit(
            f"HEAD {commit} differs from expected commit {args.expected_commit}"
        )
    pipeline = TaskPipeline(
        PipelineConfig(
            REPOSITORY,
            args.raw_root.resolve(),
            args.output_root.resolve(),
            commit,
            args.num_samples,
            args.sample_indices,
            s3_prefix=args.s3_prefix,
            profile=args.profile,
            region=args.region,
        )
    )
    print(json.dumps(pipeline.generate(), sort_keys=True))


if __name__ == "__main__":
    main()
