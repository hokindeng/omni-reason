#!/usr/bin/env python3
"""Generate bounded local Task 33 samples from staged official archives."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit
from src.pipeline.vector import GenerateOptions, PipelineError, generate_dataset


def positive(value: str) -> float:
    result = float(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def sample_indices(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a comma-separated integer list") from exc
    if not values or tuple(sorted(set(values))) != values or values[0] < 0:
        raise argparse.ArgumentTypeError("must be unique, sorted non-negative integers")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract and reorder only manifest-named local Kinetics clips; never writes S3.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--archive-index", required=True, type=Path)
    parser.add_argument("--archives-root", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("data/final"))
    parser.add_argument("--output-fps", type=positive, default=16.0)
    parser.add_argument("--output-size", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=None, help="generate only the first N deterministic candidates")
    parser.add_argument(
        "--sample-indices",
        type=sample_indices,
        default=None,
        help="generate an explicit sorted risk-based subset, for example 0,300,901",
    )
    parser.add_argument("--rejections-path", type=Path, default=None)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        raise SystemExit("--num-samples must be positive")
    if args.num_samples is not None and args.sample_indices is not None:
        raise SystemExit("--num-samples and --sample-indices are mutually exclusive")
    try:
        # Formal Validation/Full execution must originate from a clean Git
        # worktree.  The resolved full SHA becomes every sample's immutable
        # Metadata 1.2 pipeline.commit; callers cannot supply an arbitrary
        # provenance value through the CLI.
        pipeline_commit = resolve_clean_commit(TASK_ROOT.parents[2])
        summary = generate_dataset(
            args.manifest,
            args.archive_index,
            GenerateOptions(
                archives_root=args.archives_root,
                output_root=args.output_root,
                pipeline_commit=pipeline_commit,
                output_fps=args.output_fps,
                output_size=args.output_size,
                num_samples=args.num_samples,
                sample_indices=args.sample_indices,
                fail_fast=args.fail_fast,
                rejections_path=args.rejections_path or args.output_root / "Task_33_vector_generation_rejections.jsonl",
            ),
        )
    except (OSError, ValueError, subprocess.SubprocessError, PipelineError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    # A repeat invocation that skips already valid first-N samples is success.
    return 0 if summary["rejected"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
