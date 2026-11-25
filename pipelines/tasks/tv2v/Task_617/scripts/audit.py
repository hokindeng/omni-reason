#!/usr/bin/env python3
"""Audit existing Task_617 output without modifying it."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from scripts.generate import parse_indices  # noqa: E402
from src.generator import config  # noqa: E402
from src.generator.audit import audit_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--candidate-indices", type=parse_indices)
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--profile", choices=("formal", "preview"), default="formal")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    if args.allow_dirty and args.profile != "preview":
        parser.error("--allow-dirty requires --profile preview")
    indices = (
        list(range(config.EXPECTED_FULL_SAMPLES))
        if args.all
        else args.candidate_indices
    )
    result = audit_dataset(
        args.output_root,
        repository_root=REPOSITORY_ROOT,
        candidate_indices=indices,
        profile_name=args.profile,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        allow_dirty=args.allow_dirty,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
