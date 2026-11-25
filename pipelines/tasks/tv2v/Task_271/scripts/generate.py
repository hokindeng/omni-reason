#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated integers") from error
    if not result or min(result) < 0 or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("must contain unique non-negative integers")
    return tuple(sorted(result))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 271 MOSEv2 point-prompt samples."
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=positive_int)
    selection.add_argument("--sample-indices", type=indices)
    selection.add_argument("--all-samples", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--formal", action="store_true")
    parser.add_argument(
        "--allow-partial-source",
        action="store_true",
        help="Development-only: inventory an incomplete extracted source.",
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if (
        not args.audit_only
        and args.num_samples is None
        and args.sample_indices is None
        and not args.all_samples
    ):
        parser.error("generation requires an explicit sample selection")
    if args.formal and args.allow_partial_source:
        parser.error("formal generation cannot use --allow-partial-source")
    return args


def main() -> int:
    args = parse_args()
    config = PipelineConfig(
        raw_root=args.raw_root.resolve(),
        output_root=args.output_root.resolve(),
        repository_root=REPOSITORY_ROOT,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        formal=args.formal,
    )
    pipeline = TaskPipeline(config)
    candidates, exclusions, inventory = pipeline.inventory(
        require_full_source=not args.allow_partial_source
    )
    if args.inventory_json is not None:
        args.inventory_json.parent.mkdir(parents=True, exist_ok=True)
        args.inventory_json.write_text(
            json.dumps(inventory, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if args.audit_only:
        report = {
            "schema": "task271-source-audit/1",
            "status": "SOURCE_INVENTORY_PASS",
            "generation_commit": pipeline.generation_commit,
            "local_worktree_dirty": pipeline.local_dirty,
            "source_inventory": {
                key: value for key, value in inventory.items() if key != "candidates"
            },
        }
    else:
        selected = pipeline.select(
            candidates,
            num_samples=args.num_samples,
            sample_indices=args.sample_indices,
        )
        pipeline.write_exclusions(args.output_root / "exclusions.jsonl", exclusions)
        results = pipeline.generate(selected)
        report = pipeline.report(inventory, results, pipeline.generation_commit)
        report["local_worktree_dirty"] = pipeline.local_dirty
        for result in results:
            print(
                f"{result['status']}\t{result['sample_id']}\t"
                f"{result['stable_key']}\t{result['output']}"
            )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        BotoCoreError,
        ClientError,
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
