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


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit existing Task 647 canonical sample directories"
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=PIPELINE_ROOT / "raw" / "pothole_video.zip",
    )
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    parser.add_argument("--expect-count", type=non_negative_int)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--verify-source", action="store_true")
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
    pipeline = TaskPipeline(
        config,
        PotholeZipSource(config.archive, verify_source=config.verify_source),
    )
    candidates = pipeline.inventory()
    report = pipeline.audit_output_root(candidates, expect_count=args.expect_count)
    report["formal"] = config.formal
    report["source_verified"] = config.verify_source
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
