#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import TaskPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic Task 196 V2V samples")
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--sample-indices", required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        raise SystemExit("--commit must be a full lowercase SHA")
    indices = [int(value) for value in args.sample_indices.split(",")]
    pipeline = TaskPipeline(args.source_root, args.output_root, args.commit)
    for output in pipeline.generate(indices):
        print(output)


if __name__ == "__main__":
    main()

