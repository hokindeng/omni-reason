#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def sample_indices(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(sorted(int(item.strip()) for item in value.split(",") if item.strip()))
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated positive integers") from error
    if not parsed or min(parsed) <= 0 or len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError("must contain unique positive integers")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Task 347 temporal road-structure BEV samples")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=sample_indices)
    selection.add_argument("--all-samples", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--ffmpeg", default=imageio_ffmpeg.get_ffmpeg_exe())
    parser.add_argument("--report", type=Path)
    parser.add_argument("--publish-s3-uri")
    parser.add_argument("--generation-run-id")
    args = parser.parse_args()
    if bool(args.publish_s3_uri) != bool(args.generation_run_id):
        parser.error("--publish-s3-uri and --generation-run-id are required together")
    if args.publish_s3_uri and not args.formal:
        parser.error("S3 publication requires --formal")
    return args


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        raw_root=args.raw_root.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        formal=args.formal,
    )
    pipeline = TaskPipeline(config)
    candidates = pipeline.inventory()
    selected = pipeline.select(
        candidates,
        num_samples=args.num_samples,
        sample_indices=args.sample_indices,
        all_samples=args.all_samples,
    )
    report = pipeline.inventory_report(candidates)
    report["execution"] = {
        "formal": args.formal,
        "local_worktree_dirty": pipeline.local_dirty,
        "generation_commit": pipeline.generation_commit,
        "selected_candidate_indices": [candidate.index for candidate in selected],
        "selected_sample_ids": [candidate.sample_id for candidate in selected],
    }
    if not args.audit_only:
        report["execution"]["results"] = list(pipeline.generate(selected))
        if args.publish_s3_uri:
            report["execution"]["s3_objects"] = list(
                pipeline.publish(
                    selected,
                    publish_s3_uri=args.publish_s3_uri,
                    generation_run_id=args.generation_run_id,
                )
            )
    if args.report is not None:
        pipeline.write_report(args.report.resolve(), report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, RuntimeError, subprocess.CalledProcessError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
