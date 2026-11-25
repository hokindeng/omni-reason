#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.census import load_manifest
from src.pipeline.pipeline import Task612Pipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--num-samples", type=int)
    args = parser.parse_args()
    candidates = load_manifest(args.manifest)
    count = len(candidates) if args.num_samples is None else args.num_samples
    if count < 1 or count > len(candidates):
        raise ValueError("num-samples is outside the candidate manifest")
    pipeline = Task612Pipeline(
        raw_root=args.raw_root, pipeline_commit=args.pipeline_commit
    )
    results = [
        pipeline.materialize(
            output_root=args.output_root, index=index, candidate=candidates[index]
        )
        for index in range(count)
    ]
    print(
        json.dumps(
            {
                "schema": "task612-generation-report/1",
                "processed": len(results),
                "results": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
