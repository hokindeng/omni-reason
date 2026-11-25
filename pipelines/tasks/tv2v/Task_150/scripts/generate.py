#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import LaSOTSource, PipelineConfig, TaskPipeline


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def non_negative_indices(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(parsed))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert LaSOT windows into Task 150 language-grounded "
            "single-target bbox videos"
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--raw-root",
        type=Path,
        help=(
            "LaSOT root containing category ZIPs or extracted sequences, plus "
            "training_set.txt and testing_set.txt"
        ),
    )
    source.add_argument(
        "--raw-s3-prefix",
        help=(
            "S3 prefix containing the 70 LaSOT category ZIPs plus "
            "training_set.txt and testing_set.txt"
        ),
    )
    parser.add_argument(
        "--aws-profile",
        help="Optional local AWS profile used only for --raw-s3-prefix",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PIPELINE_ROOT / "output",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=non_negative_indices)
    selection.add_argument(
        "--all-samples",
        action="store_true",
        help="Explicitly select every deterministic candidate (Full generation only)",
    )
    parser.add_argument("--split", choices=("all", "train", "test"), default="all")
    parser.add_argument("--window-frames", type=positive_int, default=96)
    parser.add_argument("--stride-frames", type=positive_int, default=96)
    parser.add_argument("--min-window-frames", type=positive_int, default=32)
    parser.add_argument(
        "--manual-exclusions",
        type=Path,
        help=(
            "Optional lasot-manual-exclusions/1 JSON for empty/placeholder or "
            "visually mismatched sequence descriptions"
        ),
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument(
        "--formal",
        action="store_true",
        help=(
            "Require a clean Git worktree and bind Metadata 1.2 to its exact "
            "producing commit"
        ),
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Inspect deterministic candidates and exclusions without writing samples",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional no-overwrite JSON inventory/run report path",
    )
    args = parser.parse_args()
    if (
        not args.audit_only
        and args.num_samples is None
        and args.sample_indices is None
        and not args.all_samples
    ):
        parser.error(
            "generation requires --num-samples, --sample-indices, or --all-samples"
        )
    return args


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        raw_root=args.raw_root.resolve() if args.raw_root is not None else None,
        raw_s3_prefix=(
            args.raw_s3_prefix.rstrip("/")
            if args.raw_s3_prefix is not None
            else None
        ),
        aws_profile=args.aws_profile,
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        window_frames=args.window_frames,
        stride_frames=args.stride_frames,
        min_window_frames=args.min_window_frames,
        split=args.split,
        formal=args.formal,
        manual_exclusions=(
            args.manual_exclusions.resolve()
            if args.manual_exclusions is not None
            else None
        ),
    )
    with LaSOTSource(
        raw_root=config.raw_root,
        raw_s3_prefix=config.raw_s3_prefix,
        aws_profile=config.aws_profile,
    ) as source:
        pipeline = TaskPipeline(config, source)
        candidates, exclusions = pipeline.inventory()
        report = pipeline.inventory_report(candidates, exclusions)
        selected = (
            pipeline.select(
                candidates,
                num_samples=args.num_samples,
                sample_indices=args.sample_indices,
            )
            if args.all_samples
            or args.num_samples is not None
            or args.sample_indices is not None
            else ()
        )
        report["execution"] = {
            "formal": config.formal,
            "local_worktree_dirty": pipeline.local_dirty,
            "generation_commit": pipeline.generation_commit,
            "selected_candidate_indices": [candidate.index for candidate in selected],
            "selected_sample_ids": [candidate.sample_id for candidate in selected],
        }
        if not args.audit_only:
            if not selected:
                raise ValueError("No candidates selected for generation")
            pipeline.write_exclusions(
                config.output_root / "exclusions.jsonl", exclusions
            )
            results = pipeline.generate(selected)
            report["execution"]["results"] = [
                {key: value for key, value in result.items() if key != "output"}
                for result in results
            ]
            for result in results:
                print(
                    f"{result['status']}\t{result['sample_id']}\t"
                    f"{result['stable_key']}\t{result['output']}"
                )
        if args.report is not None:
            pipeline.write_report(args.report.resolve(), report)
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        BotoCoreError,
        ClientError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
