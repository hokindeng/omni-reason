#!/usr/bin/env python3
"""Standard Task 544 generation entry point."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import TaskPipeline  # noqa: E402


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def candidate_refs(value: str) -> tuple[str, ...]:
    parsed = tuple(item.strip() for item in value.split(",") if item.strip())
    if not parsed:
        raise argparse.ArgumentTypeError(
            "must contain at least one canonical source reference"
        )
    if len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique source references")
    return parsed


def full_commit_sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError(
            "must be a full 40-character lowercase Git commit SHA"
        )
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate three-source Task 544 TV2V samples"
    )
    parser.add_argument(
        "--source-cache-root",
        type=Path,
        help="Local cache for the pinned DeepStab, BIT/StabFR, and MotionStab Raw objects",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--profile", help="AWS profile; omit for the default credential chain"
    )
    parser.add_argument(
        "--num-samples",
        type=positive_int,
        help="Process the first N canonical candidates, including valid skipped samples",
    )
    parser.add_argument(
        "--candidate-refs",
        type=candidate_refs,
        help=(
            "Comma-separated canonical references such as "
            "DeepStab/Regular/10@0,BIT/largeParallax3@0,MotionStab/Zooming/0@0"
        ),
    )
    parser.add_argument(
        "--stage",
        choices=("local", "validation", "final"),
        default="local",
        help="local is safe; validation is Gate B evidence; final requires merged Gate B code",
    )
    parser.add_argument("--pr-number", type=positive_int)
    parser.add_argument("--head-sha", type=full_commit_sha)
    parser.add_argument("--generation-run-id")
    parser.add_argument("--approved-merge-commit", type=full_commit_sha)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    if args.local_only:
        if args.stage != "local":
            parser.error("--local-only cannot be combined with a non-local --stage")
        args.stage = "local"
    if args.num_samples is not None and args.candidate_refs is not None:
        parser.error("--num-samples and --candidate-refs are mutually exclusive")
    if args.stage == "validation" and (args.pr_number is None or args.head_sha is None):
        parser.error("--stage validation requires --pr-number and --head-sha")
    if args.stage == "validation" and (
        args.generation_run_id is None
        or not re.fullmatch(r"[0-9a-f]{64}", args.generation_run_id)
    ):
        parser.error(
            "--stage validation requires --generation-run-id as a 64-character lowercase SHA-256"
        )
    if args.stage != "validation" and (
        args.pr_number is not None or args.head_sha is not None
    ):
        parser.error(
            "--pr-number and --head-sha are only valid with --stage validation"
        )
    if args.stage == "final" and (
        args.generation_run_id is None
        or not re.fullmatch(r"[0-9a-f]{64}", args.generation_run_id)
    ):
        parser.error("--stage final requires a content-addressed --generation-run-id")
    if args.stage == "local" and args.generation_run_id is not None:
        parser.error("--generation-run-id is only valid for Validation or Final")
    if args.stage == "final" and args.approved_merge_commit is None:
        parser.error(
            "--stage final requires --approved-merge-commit after Gate B merge"
        )
    if args.stage != "final" and args.approved_merge_commit is not None:
        parser.error("--approved-merge-commit is only valid with --stage final")
    values = {
        "source_cache_root": args.source_cache_root,
        "output_root": args.output_root,
        "profile": args.profile,
        "num_samples": args.num_samples,
        "candidate_refs": args.candidate_refs,
        "stage": args.stage,
        "pr_number": args.pr_number,
        "head_sha": args.head_sha,
        "generation_run_id": args.generation_run_id,
        "approved_merge_commit": args.approved_merge_commit,
    }
    pipeline = TaskPipeline(
        {key: value for key, value in values.items() if value is not None}
    )
    outputs = pipeline.run()
    print(
        f"Generated, validated, and retained {len(outputs)} sample(s) for {args.stage}"
    )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
