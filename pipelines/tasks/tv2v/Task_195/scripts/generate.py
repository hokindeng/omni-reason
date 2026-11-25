#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402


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
        raise argparse.ArgumentTypeError(
            "must contain unique non-negative integer candidate indices"
        )
    return tuple(sorted(parsed))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build deterministic GOT-10k Subject Auto Reframe samples"
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Extracted GOT-10k root containing train/ and val/",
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
        help="Explicitly select all eligible candidates; intended for Full only",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Compute the exact source/candidate census without writing samples",
    )
    parser.add_argument(
        "--formal",
        action="store_true",
        help="Require a clean Git worktree and bind Metadata to exact HEAD",
    )
    parser.add_argument(
        "--allow-fixture-source",
        action="store_true",
        help="Permit non-official train/val sequence counts for local tests only",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    has_selection = (
        args.num_samples is not None
        or args.sample_indices is not None
        or args.all_samples
    )
    if args.audit_only and has_selection:
        parser.error("--audit-only cannot be combined with sample selection")
    if not args.audit_only and not has_selection:
        parser.error(
            "generation requires --num-samples, --sample-indices, or --all-samples"
        )
    if args.formal and args.allow_fixture_source:
        parser.error("--formal forbids --allow-fixture-source")
    return args


def main() -> int:
    args = parse_args()
    pipeline = TaskPipeline(
        PipelineConfig(
            raw_root=args.raw_root.resolve(),
            output_root=args.output_root.resolve(),
            repository_root=REPOSITORY_ROOT,
            ffmpeg=args.ffmpeg,
            ffprobe=args.ffprobe,
            formal=args.formal,
            allow_fixture_source=args.allow_fixture_source,
        )
    )
    candidates, exclusions = pipeline.inventory()
    inventory = pipeline.inventory_report(candidates, exclusions)
    selected = (
        ()
        if args.audit_only
        else pipeline.select(
            candidates,
            num_samples=args.num_samples,
            sample_indices=args.sample_indices,
            all_samples=args.all_samples,
        )
    )
    results = None if args.audit_only else pipeline.generate(selected)
    report = pipeline.run_report(
        inventory=inventory,
        selected=selected,
        results=results,
    )
    report["source_census"] = inventory
    if args.report is not None:
        pipeline.write_report(args.report.resolve(), report)
    summary = {
        "schema_version": report["schema_version"],
        "formal": report["formal"],
        "generation_commit": report["pipeline"]["commit"],
        "eligible_candidate_count": inventory["eligible_candidate_count"],
        "exclusion_count": inventory["exclusion_count"],
        "selected_sample_ids": report["selected_sample_ids"],
        "result_status_counts": {},
        "report": str(args.report.resolve()) if args.report is not None else None,
    }
    if results is not None:
        for result in results:
            status = result["status"]
            summary["result_status_counts"][status] = (
                summary["result_status_counts"].get(status, 0) + 1
            )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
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
