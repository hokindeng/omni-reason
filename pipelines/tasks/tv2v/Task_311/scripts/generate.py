#!/usr/bin/env python3
"""Generate deterministic Task 311 sample packages from staged NExT-QA Raw."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import NExTQASource, PipelineConfig, Task311Pipeline  # noqa: E402
from src.pipeline.composite_raw import load_inventory  # noqa: E402
from src.pipeline.source_screening import load_source_screening  # noqa: E402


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
    parser.add_argument("--output-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=indices)
    selection.add_argument("--all-samples", action="store_true")
    parser.add_argument("--raw-inventory", type=Path)
    parser.add_argument("--source-screening", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--allow-fixture-counts", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        dataset_root=args.dataset_root.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        raw_inventory_path=(
            None if args.raw_inventory is None else args.raw_inventory.resolve()
        ),
        source_screening_path=(
            None if args.source_screening is None else args.source_screening.resolve()
        ),
        formal=args.formal,
        require_official_counts=not args.allow_fixture_counts,
    )
    raw_inventory = (
        None
        if config.raw_inventory_path is None
        else load_inventory(config.raw_inventory_path)
    )
    screening = (
        None
        if config.source_screening_path is None
        else load_source_screening(
            config.source_screening_path,
            raw_inventory=raw_inventory,
        )
    )
    source = NExTQASource(
        config.dataset_root,
        require_official_counts=config.require_official_counts,
        require_media=False,
        source_screening=screening,
    )
    pipeline = Task311Pipeline(config, source)
    candidates = pipeline.candidates()
    selected = pipeline.select(
        candidates,
        num_samples=args.num_samples,
        sample_indices=args.sample_indices,
        all_samples=args.all_samples,
    )
    results = pipeline.generate(selected)
    report = pipeline.inventory_report()
    report["execution"] = {
        "formal": config.formal,
        "local_worktree_dirty": pipeline.local_dirty,
        "generation_commit": pipeline.generation_commit,
        "selected_candidate_indices": [candidate.ordinal for candidate in selected],
        "selected_sample_ids": [candidate.sample_id for candidate in selected],
        "results": [
            {key: value for key, value in result.items() if key != "output"}
            for result in results
        ],
    }
    pipeline.write_report(args.report.resolve(), report)
    for result in results:
        print(
            f"{result['status']}\t{result['sample_id']}\t"
            f"{result['source_sample_id']}\t{result['output']}"
        )
    print(
        json.dumps(
            {
                "schema": "task311-generation-summary/1",
                "candidate_count": len(candidates),
                "selected_count": len(selected),
                "formal": config.formal,
                "generation_commit": pipeline.generation_commit,
                "created": sum(result["status"] == "CREATED" for result in results),
                "skipped_exact": sum(
                    result["status"] == "SKIPPED_EXACT" for result in results
                ),
            },
            sort_keys=True,
        )
    )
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
