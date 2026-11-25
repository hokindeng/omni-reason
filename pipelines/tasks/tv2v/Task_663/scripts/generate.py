#!/usr/bin/env python3
"""Generate Task 663 samples from the immutable shared BridgeData ZIP."""

import argparse
from pathlib import Path
import sys

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--cache-root")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-ordinal", action="append", type=int)
    parser.add_argument("--deadline-epoch", type=int)
    args = parser.parse_args()
    generate(args, TASK_ROOT.parents[2])


if __name__ == "__main__":
    main()
