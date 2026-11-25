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


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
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
        description="Generate deterministic Task 285 SA-V mask-correction samples."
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
        help=(
            "Audit an extracted canonical train-shard prefix. Formal Full may use "
            "this only together with --streamed-full-shard and its exact shard facts."
        ),
    )
    parser.add_argument(
        "--index-offset",
        type=non_negative_int,
        default=0,
        help="Global candidate offset for a later canonical shard batch.",
    )
    parser.add_argument("--streamed-full-shard", action="store_true")
    parser.add_argument("--expected-shard-name")
    parser.add_argument("--expected-shard-videos", type=positive_int)
    parser.add_argument("--expected-shard-manual-masklets", type=positive_int)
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
    if not args.allow_partial_source and args.index_offset != 0:
        parser.error("--index-offset requires --allow-partial-source")
    shard_fields = (
        args.expected_shard_name,
        args.expected_shard_videos,
        args.expected_shard_manual_masklets,
    )
    if args.streamed_full_shard:
        if not args.formal or not args.allow_partial_source:
            parser.error(
                "--streamed-full-shard requires --formal and --allow-partial-source"
            )
        if args.audit_only or args.num_samples is not None:
            parser.error(
                "--streamed-full-shard requires --all-samples or explicit "
                "--sample-indices generation"
            )
        if any(value is None for value in shard_fields):
            parser.error("--streamed-full-shard requires all exact shard facts")
    elif any(value is not None for value in shard_fields):
        parser.error("exact shard facts require --streamed-full-shard")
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
        )
    )
    candidates, exclusions, inventory = pipeline.inventory(
        require_full_source=not args.allow_partial_source,
        index_offset=args.index_offset,
    )
    if args.streamed_full_shard:
        actual_shards = sorted({candidate.source_shard for candidate in candidates})
        expected_shards = [args.expected_shard_name]
        if actual_shards != expected_shards:
            raise ValueError(
                f"streamed Full shard mismatch: expected={expected_shards}, "
                f"actual={actual_shards}"
            )
        if inventory["video_count"] != args.expected_shard_videos:
            raise ValueError(
                "streamed Full video count mismatch: "
                f"expected={args.expected_shard_videos}, "
                f"actual={inventory['video_count']}"
            )
        if inventory["manual_masklet_count"] != args.expected_shard_manual_masklets:
            raise ValueError(
                "streamed Full manual-masklet count mismatch: "
                f"expected={args.expected_shard_manual_masklets}, "
                f"actual={inventory['manual_masklet_count']}"
            )
        if inventory["missing_video_count"] != 0:
            raise ValueError(
                "streamed Full shard is incomplete: "
                f"missing_videos={inventory['missing_video_count']}"
            )
        inventory["streamed_full_shard"] = {
            "name": args.expected_shard_name,
            "global_start_index": args.index_offset,
            "global_end_index": args.index_offset + len(candidates) - 1,
        }
    if args.inventory_json is not None:
        args.inventory_json.parent.mkdir(parents=True, exist_ok=True)
        args.inventory_json.write_text(
            json.dumps(inventory, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if args.audit_only:
        report = {
            "schema": "task285-source-audit/1",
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
                f"{result['stable_key']}\t{result['noise_mode']}\t{result['output']}"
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
        FileExistsError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
