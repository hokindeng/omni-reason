#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402


def indices(value: str) -> tuple[int, ...]:
    parsed = tuple(int(item) for item in value.split(","))
    if not parsed or len(set(parsed)) != len(parsed) or min(parsed) < 0:
        raise argparse.ArgumentTypeError("use unique comma-separated non-negative indices")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate canonical Task 744 TV2V samples")
    parser.add_argument("--source-root", type=Path, default=PIPELINE_ROOT / "raw" / "SegRWMA")
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    parser.add_argument("--sample-indices", type=indices)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    config = PipelineConfig(args.source_root.resolve(), args.output_root.resolve(), REPOSITORY_ROOT, args.formal)
    pipeline = TaskPipeline(config)
    inventory = pipeline.inventory()
    selected = pipeline.select(inventory, args.sample_indices)
    results = pipeline.generate(selected)
    report = {"schema": "task744-generation-report/1", "candidate_count": len(inventory), "selected_count": len(selected), "generation_commit": pipeline.commit, "formal": args.formal, "results": results}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
