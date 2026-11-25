#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import PipelineConfig
from src.pipeline.source import inventory_stsvd, write_inventory


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only STSVD paired-video inventory")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-sequences", type=int)
    args = parser.parse_args()
    PipelineConfig(args.dataset_root, max_sequences=args.max_sequences).validate()
    sequences = inventory_stsvd(args.dataset_root, args.max_sequences)
    invalid = [item.sequence_id for item in sequences if not item.valid]
    if invalid:
        raise SystemExit(f"invalid paired sequences: {invalid}")
    write_inventory(args.output, sequences)
    print(f"inventoried {len(sequences)} paired sequence(s)")
    print(f"frame_pairs={sum(item.frame_count_smoky for item in sequences)}")


if __name__ == "__main__":
    main()
