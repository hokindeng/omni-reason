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

from src.pipeline import PipelineConfig, PotholeZipSource, TaskPipeline  # noqa: E402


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
        description="Convert Pothole Videos v3 into canonical Task 647 samples"
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=PIPELINE_ROOT / "raw" / "pothole_video.zip",
        help="Path to the exact public pothole_video.zip Raw object",
    )
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=non_negative_indices)
    selection.add_argument("--all-samples", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--verify-source", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        archive=args.archive.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        formal=args.formal,
        verify_source=args.verify_source or args.formal,
    )
    source = PotholeZipSource(config.archive, verify_source=config.verify_source)
    pipeline = TaskPipeline(config, source)
    candidates = pipeline.inventory()
    report = pipeline.inventory_report(candidates)
    selected = pipeline.select(
        candidates,
        num_samples=args.num_samples,
        sample_indices=args.sample_indices,
    )
    report["execution"] = {
        "formal": config.formal,
        "source_verified": config.verify_source,
        "local_worktree_dirty": pipeline.local_dirty,
        "generation_commit": pipeline.generation_commit,
        "selected_candidate_indices": [candidate.index for candidate in selected],
        "selected_sample_ids": [candidate.sample_id for candidate in selected],
    }
    if not args.audit_only:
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
        FileNotFoundError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
