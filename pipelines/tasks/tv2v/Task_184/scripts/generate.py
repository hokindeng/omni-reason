#!/usr/bin/env python3
"""Canonical Task_184 generation entry point."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate


def _repository_root() -> Path:
    value = subprocess.check_output(
        ["git", "-C", str(TASK_ROOT), "rev-parse", "--show-toplevel"],
        text=True,
        encoding="utf-8",
    ).strip()
    return Path(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-raw-sha256", action="store_true")
    parser.add_argument("--result-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = generate(
        raw_root=args.raw_root.resolve(),
        output_root=args.output_root.resolve(),
        work_root=args.work_root.resolve(),
        repository_root=_repository_root(),
        num_samples=args.num_samples,
        workers=args.workers,
        verify_raw_sha256=not args.skip_raw_sha256,
    )
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
