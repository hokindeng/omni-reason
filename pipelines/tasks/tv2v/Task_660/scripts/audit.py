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


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def sha256_digest(value: str) -> str:
    lowered = value.lower()
    if len(lowered) != 64 or any(character not in "0123456789abcdef" for character in lowered):
        raise argparse.ArgumentTypeError("must be a lowercase SHA-256 digest")
    return lowered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit Task 660 canonical sample directories"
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
    parser.add_argument("--expect-count", type=non_negative_int)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--expected-inventory-sha256", type=sha256_digest)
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
    pipeline = TaskPipeline(
        config,
        PHAVSource(
            config.source_root,
            config.source_inventory,
            expected_inventory_sha256=config.expected_inventory_sha256,
            formal=config.formal,
        ),
    )
    candidates = pipeline.inventory()
    report = pipeline.audit_output_root(candidates, expect_count=args.expect_count)
    report["formal"] = config.formal
    report["local_worktree_dirty"] = pipeline.local_dirty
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
