#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import generate


def _parse_indices(value: str) -> list[int]:
    try:
        indices = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("indices must be comma-separated integers") from error
    if not indices or indices != sorted(set(indices)) or indices[0] < 0:
        raise argparse.ArgumentTypeError(
            "indices must be non-empty, non-negative, strictly increasing, and unique"
        )
    return indices


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inventory",
        type=Path,
        required=True,
        help="Frozen post-ingest source inventory; no placeholder inventory is accepted.",
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--indices", type=_parse_indices)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    generated = generate(
        inventory_path=args.inventory,
        raw_root=args.raw_root,
        output_root=args.output,
        num_samples=args.num_samples,
        indices=args.indices,
        resume=args.resume,
        repository_root=ROOT.parents[2],
    )
    for sample in generated:
        print(sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
