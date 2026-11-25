#!/usr/bin/env python3
"""Compare two independent Task_617 renders for D0-D3 reproducibility."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from scripts.generate import parse_indices  # noqa: E402
from src.generator.repro import compare_reproducibility  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-root", required=True)
    parser.add_argument("--second-root", required=True)
    parser.add_argument("--candidate-indices", type=parse_indices, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    result = compare_reproducibility(
        args.first_root,
        args.second_root,
        candidate_indices=args.candidate_indices,
        ffmpeg=args.ffmpeg,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
