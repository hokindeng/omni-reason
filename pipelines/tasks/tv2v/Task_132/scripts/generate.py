#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import resolve_clean_commit  # noqa: E402
from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def sample_indices(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(parsed))


def full_sha(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError(
            "must be a full lowercase 40-character commit SHA"
        )
    return value


def digest(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("must be a lowercase SHA-256 digest")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 132 HazeWorld dehazing samples"
    )
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--raw-cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=sample_indices)
    parser.add_argument(
        "--stage",
        choices=("local", "validation", "full"),
        default="local",
    )
    parser.add_argument("--generation-run-id", type=digest)
    parser.add_argument("--s3-prefix")
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--expected-commit", type=full_sha)
    parser.add_argument("--audit-output", type=Path)
    return parser.parse_args()


def validate_stage(args: argparse.Namespace) -> None:
    if args.stage == "local":
        if args.generation_run_id is not None or args.s3_prefix is not None:
            raise SystemExit("local stage does not accept generation-run-id or s3-prefix")
        return
    if args.generation_run_id is None or args.s3_prefix is None:
        raise SystemExit("formal Validation/Full requires generation-run-id and s3-prefix")
    if args.stage == "validation":
        expected = (
            "s3://__OMNI_TV2V_BUCKET__/validation/Task_132_outdoor_video_dehazing/"
            f"runs/{args.generation_run_id}/gate-b/"
        )
        if args.s3_prefix != expected:
            raise SystemExit(f"Validation s3-prefix must equal {expected}")
        if args.sample_indices is None or args.num_samples is not None:
            raise SystemExit(
                "Gate B Validation requires explicit risk-based sample-indices"
            )
    else:
        expected = (
            "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
            "Task_132_outdoor_video_dehazing/"
        )
        if args.s3_prefix != expected:
            raise SystemExit(f"Full s3-prefix must equal {expected}")
        if args.sample_indices is not None or args.num_samples is not None:
            raise SystemExit(
                "Full generation must process the complete frozen inventory"
            )


def main() -> None:
    args = parse_args()
    validate_stage(args)
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    if args.expected_commit is not None and args.expected_commit != commit:
        raise SystemExit(
            f"clean HEAD {commit} differs from --expected-commit {args.expected_commit}"
        )
    config = PipelineConfig(
        repository_root=REPOSITORY_ROOT,
        source_inventory=args.source_inventory.resolve(),
        raw_cache_root=args.raw_cache_root.resolve(),
        output_root=args.output_root.resolve(),
        expected_commit=commit,
        sample_indices=args.sample_indices,
        num_samples=args.num_samples,
        s3_prefix=args.s3_prefix,
        profile=args.profile,
        region=args.region,
        workers=args.workers,
    )
    pipeline = TaskPipeline(config)
    audit = pipeline.validate_output_set()
    audit.update(
        {
            "schema_version": "task132-generation-audit/1",
            "stage": args.stage,
            "generation_run_id": args.generation_run_id,
            "code_commit": commit,
            "source_inventory_sha256": pipeline.inventory.file_sha256,
            "source_archive_sha256": pipeline.inventory.archive_sha256,
            "s3_prefix": args.s3_prefix,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    if args.audit_output is not None:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        args.audit_output.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                key: audit[key]
                for key in (
                    "stage",
                    "sample_count",
                    "unique_fingerprints",
                    "code_commit",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
