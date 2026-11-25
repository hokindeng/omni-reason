#!/usr/bin/env python3
"""Generate Task_327 four-file samples from Apple Hypersim v1 Raw data."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
RUNTIME_BIN = PIPELINE_ROOT / "scripts" / "bin"
os.environ["PATH"] = os.pathsep.join(
    (str(Path(sys.executable).parent), str(RUNTIME_BIN), os.environ.get("PATH", ""))
)
sys.path.insert(0, str(PIPELINE_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402
from src.pipeline.sources import default_raw_source  # noqa: E402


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
    if (
        not result
        or any(item < 0 for item in result)
        or len(set(result)) != len(result)
    ):
        raise argparse.ArgumentTypeError("indices must be non-negative and unique")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-csv",
        type=Path,
        help=(
            "Testing/preflight override for the official split catalog; "
            "formal runs reuse the pinned Hypersim catalog in Task_137 Raw S3"
        ),
    )
    parser.add_argument(
        "--source-root",
        default=default_raw_source(),
        help=(
            "Composite Raw S3 by default: Task_327 diffuse targets plus shared "
            "Task_137 RGB/validity; testing also accepts a single local/HTTP root"
        ),
    )
    parser.add_argument(
        "--output-root", type=Path, default=PIPELINE_ROOT / "output"
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument(
        "--candidate-indices",
        type=candidate_indices,
        help="Comma-separated deterministic candidate ordinals",
    )
    parser.add_argument(
        "--allow-catalog-subset",
        action="store_true",
        help="Testing only: skip exact official catalog reconciliation",
    )
    args = parser.parse_args()
    commit = resolve_clean_commit(REPOSITORY_ROOT)
    outputs = TaskPipeline(
        PipelineConfig(
            source_root=args.source_root,
            output_root=args.output_root,
            pipeline_commit=commit,
            split_csv=args.split_csv,
            num_samples=args.num_samples,
            candidate_indices=args.candidate_indices,
            strict_catalog=not args.allow_catalog_subset,
        )
    ).run()
    print(f"done: generated/validated {len(outputs)} sample(s)")


if __name__ == "__main__":
    main()
