#!/usr/bin/env python3
"""Generate Task 47 metric-depth four-file samples from frozen Raw data."""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import resolve_clean_commit
from src.pipeline import PipelineConfig, TaskPipeline
from src.pipeline.config import DEFAULT_LEDGER, RAW_S3_URI
from src.pipeline.s3_output import S3Output


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def candidate_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be comma-separated non-negative integers"
        ) from error
    if not result or any(item < 0 for item in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("indices must be non-negative and unique")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default=RAW_S3_URI)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument(
        "--output-root",
        default=str(PIPELINE_ROOT / "output"),
        help="local directory or commit-bound s3:// prefix",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--candidate-indices", type=candidate_indices)
    args = parser.parse_args()
    repository_root = Path(
        subprocess.run(
            ["git", "-C", str(PIPELINE_ROOT), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()
    )
    generation_commit = resolve_clean_commit(repository_root)
    output_is_s3 = args.output_root.startswith("s3://")
    temporary = tempfile.TemporaryDirectory(prefix="task47-s3-output-") if output_is_s3 else None
    local_output = Path(temporary.name) if temporary else Path(args.output_root)
    config = PipelineConfig(
        raw_root=args.raw_root,
        ledger=args.ledger,
        output_root=local_output,
        generation_commit=generation_commit,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_indices,
    )
    pipeline = TaskPipeline(config)
    remote = (
        S3Output(args.output_root, expected_commit=generation_commit)
        if output_is_s3
        else None
    )
    existing_remote: set[str] = set()
    try:
        if remote is not None:
            for candidate in pipeline.selected_candidates():
                if remote.download_existing(candidate.sample_id, local_output):
                    existing_remote.add(candidate.sample_id)
        outputs = pipeline.run()
        if remote is not None:
            for output in outputs:
                if output.name not in existing_remote:
                    remote.publish_new(output)
        print(f"done: generated/validated {len(outputs)} sample(s)")
    finally:
        if temporary is not None:
            temporary.cleanup()


if __name__ == "__main__":
    main()
