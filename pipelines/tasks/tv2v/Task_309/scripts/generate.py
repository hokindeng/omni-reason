#!/usr/bin/env python3
"""Generate deterministic Task 309 samples from safely materialized VidOR Raw."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import PipelineConfig, Task309Pipeline, VidORSource  # noqa: E402


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def indices(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not parsed or min(parsed) < 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(parsed))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--video-archive-name",
        action="append",
        dest="video_archive_names",
        required=True,
        help="repeat once for each official video ZIP represented in this run",
    )
    parser.add_argument("--raw-source-receipt", type=Path)
    parser.add_argument("--output-root", type=Path, default=TASK_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=indices)
    selection.add_argument("--all-samples", action="store_true")
    selection.add_argument("--available-only", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--allow-fixture-counts", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        not args.audit_only
        and args.num_samples is None
        and args.sample_indices is None
        and not args.all_samples
        and not args.available_only
    ):
        parser.error(
            "generation requires --num-samples, --sample-indices, --all-samples, "
            "or --available-only"
        )
    return args


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        dataset_root=args.dataset_root.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        video_archive_names=tuple(args.video_archive_names),
        raw_source_receipt=(
            None
            if args.raw_source_receipt is None
            else args.raw_source_receipt.resolve()
        ),
        formal=args.formal,
        require_official_counts=not args.allow_fixture_counts,
    )
    source = VidORSource(
        config.dataset_root,
        require_official_counts=config.require_official_counts,
    )
    pipeline = Task309Pipeline(config, source)
    candidates = pipeline.candidates()
    report = pipeline.inventory_report()
    report["execution"] = {
        "formal": config.formal,
        "local_worktree_dirty": pipeline.local_dirty,
        "generation_commit": pipeline.generation_commit,
        "video_archive_names": sorted(config.video_archive_names),
        "selected_candidate_indices": [],
        "selected_sample_ids": [],
        "results": [],
    }
    if not args.audit_only:
        selected = pipeline.select(
            candidates,
            num_samples=args.num_samples,
            sample_indices=args.sample_indices,
            all_samples=args.all_samples,
            available_only=args.available_only,
        )
        report["execution"]["selected_candidate_indices"] = [
            candidate.ordinal for candidate in selected
        ]
        report["execution"]["selected_sample_ids"] = [
            candidate.sample_id for candidate in selected
        ]
        results = pipeline.generate(selected)
        report["execution"]["results"] = [
            {key: value for key, value in result.items() if key != "output"}
            for result in results
        ]
        for result in results:
            print(
                f"{result['status']}\t{result['sample_id']}\t"
                f"{result['source_sample_id']}\t{result['output']}"
            )
    if args.report is not None:
        pipeline.write_report(args.report.resolve(), report)
    console = {
        "schema": "task309-generation-summary/1",
        "candidate_count": report["candidate_count"],
        "inventory_sha256": report["inventory_sha256"],
        "formal": config.formal,
        "generation_commit": pipeline.generation_commit,
        "selected_sample_ids": report["execution"]["selected_sample_ids"],
        "results": report["execution"]["results"],
    }
    print(json.dumps(console, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
