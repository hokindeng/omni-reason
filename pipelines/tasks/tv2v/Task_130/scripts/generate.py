#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import DatasetArchives, PipelineConfig, TaskPipeline
from src.pipeline.config import MAX_GATE_B_SAMPLES, VALIDATION_PR
from src.pipeline.validation_store import generate_validation_samples


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def sample_index_list(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(parsed))


def full_sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("must be a full lowercase 40-character commit SHA")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic complete-sequence Task 130 deblurring samples"
    )
    parser.add_argument("--raw-root", type=Path, help="Directory containing the four canonical ZIPs")
    parser.add_argument(
        "--range-read",
        action="store_true",
        help="Read selected members from canonical S3 ZIPs with a bounded local range cache",
    )
    parser.add_argument("--range-cache-root", type=Path, default=PIPELINE_ROOT / ".range-cache")
    parser.add_argument("--profile", help="AWS profile; omit for the default credential chain")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=sample_index_list)
    parser.add_argument(
        "--stage",
        choices=("local", "validation"),
        default="local",
        help="Validation writes only to PR 184's exact-head Gate B prefix",
    )
    parser.add_argument("--pr-number", type=positive_int)
    parser.add_argument("--head-sha", type=full_sha)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Verify and print the frozen inventory without reading frame payloads",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "validation":
        if args.pr_number != VALIDATION_PR or args.head_sha is None:
            raise SystemExit(
                f"Validation requires --pr-number {VALIDATION_PR} and --head-sha <exact HEAD>"
            )
        selected_count = (
            args.num_samples
            if args.num_samples is not None
            else len(args.sample_indices or ())
        )
        if not selected_count or selected_count > MAX_GATE_B_SAMPLES:
            raise SystemExit(
                f"Validation requires an explicit selection of 1-{MAX_GATE_B_SAMPLES} samples"
            )
    elif args.pr_number is not None or args.head_sha is not None:
        raise SystemExit("--pr-number and --head-sha are valid only for --stage validation")

    config = PipelineConfig(
        output_root=args.output_root,
        raw_root=args.raw_root,
        range_read=args.range_read,
        range_cache_root=args.range_cache_root,
        profile=args.profile,
        region=args.region,
        num_samples=args.num_samples,
        sample_indices=args.sample_indices,
    )
    with DatasetArchives(config) as archives:
        pipeline = TaskPipeline(config)
        if args.audit_only:
            candidates = pipeline.inventory(archives)
            print(
                f"sequences={len(candidates)} "
                f"frame_pairs={sum(len(candidate.frame_names) for candidate in candidates)}"
            )
            for candidate in candidates:
                print(
                    f"{candidate.index:03d}\t{candidate.stable_key}\t"
                    f"{len(candidate.frame_names)}\t"
                    f"{candidate.frame_names[0]}-{candidate.frame_names[-1]}"
                )
            return
        if args.stage == "validation":
            prefix = (
                "s3://__OMNI_TV2V_BUCKET__/validation/Task_130_video_motion_deblurring/"
                f"pr-{args.pr_number}/{args.head_sha}/gate-b"
            )
            outputs = generate_validation_samples(pipeline, archives, prefix)
        else:
            outputs = [str(path) for path in pipeline.generate(archives)]
    for output in outputs:
        print(output)
    print(f"validated {len(outputs)} sample(s)")


if __name__ == "__main__":
    main()
