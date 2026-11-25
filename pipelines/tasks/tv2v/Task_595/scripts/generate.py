#!/usr/bin/env python3
"""Generate deterministic Task 595 four-file samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import generate_dataset  # noqa: E402


def parse_rows(value: str) -> list[int]:
    rows = [int(item) for item in value.split(",") if item.strip()]
    if not rows:
        raise argparse.ArgumentTypeError("candidate row list is empty")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=TASK_ROOT.parents[2])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--num-samples", type=int)
    group.add_argument("--candidate-rows", type=parse_rows)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--docker-executable", default="docker")
    args = parser.parse_args()
    report = generate_dataset(
        source_jsonl=args.source_jsonl,
        output_root=args.output_root,
        repository_root=args.repository_root,
        candidate_rows=args.candidate_rows,
        num_samples=args.num_samples,
        timeout_seconds=args.timeout_seconds,
        docker_executable=args.docker_executable,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
