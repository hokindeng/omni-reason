#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PHAVSource, PipelineConfig, TaskPipeline  # noqa: E402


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


def sha256_digest(value: str) -> str:
    lowered = value.lower()
    if len(lowered) != 64 or any(character not in "0123456789abcdef" for character in lowered):
        raise argparse.ArgumentTypeError("must be a lowercase SHA-256 digest")
    return lowered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Task 660 PHAV human-motion-trail overlay videos"
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=PIPELINE_ROOT / "raw" / "phav-v2" / "videos",
    )
    parser.add_argument(
        "--source-inventory",
        type=Path,
        default=(
            PIPELINE_ROOT
            / "raw"
            / "phav-v2-rgb-instance-source-inventory-v4.json"
        ),
    )
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=non_negative_indices)
    selection.add_argument("--all-samples", action="store_true")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--expected-inventory-sha256", type=sha256_digest)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe") or "ffprobe")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        source_root=args.source_root.resolve(),
        source_inventory=args.source_inventory.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        formal=args.formal,
        expected_inventory_sha256=args.expected_inventory_sha256,
    )
    source = PHAVSource(
        config.source_root,
        config.source_inventory,
        expected_inventory_sha256=config.expected_inventory_sha256,
        formal=config.formal,
    )
    pipeline = TaskPipeline(config, source)
    candidates = pipeline.inventory()
    selected = pipeline.select(
        candidates,
        num_samples=args.num_samples,
        sample_indices=args.sample_indices,
        all_samples=args.all_samples,
    )
    report = pipeline.inventory_report(candidates)
    report["execution"] = {
        "formal": config.formal,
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
