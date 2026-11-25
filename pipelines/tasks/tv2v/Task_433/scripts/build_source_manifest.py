#!/usr/bin/env python3
"""Build a frozen Task 433 window manifest from extracted SoccerNet-GSR v1.3."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import DEFAULT_STRIDE_FRAMES
from src.pipeline.source import build_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--train-archive", type=Path, required=True)
    parser.add_argument("--valid-archive", type=Path, required=True)
    parser.add_argument("--test-archive", type=Path, required=True)
    parser.add_argument("--stride-frames", type=int, default=DEFAULT_STRIDE_FRAMES, help="Sliding-window start step in frames (1..150); default 5 (0.2 seconds).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audit = build_manifest(
        args.dataset_root,
        args.output,
        args.audit_output,
        stride_frames=args.stride_frames,
        archive_paths={
            "train": args.train_archive,
            "valid": args.valid_archive,
            "test": args.test_archive,
        },
    )
    print(json.dumps(audit, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
