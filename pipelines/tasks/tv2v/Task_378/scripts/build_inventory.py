#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.source import build_inventory  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-parquet", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.metadata_parquet:
        rows.extend(pq.read_table(path).to_pylist())
    inventory = build_inventory(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: inventory[key] for key in (
        "source_row_count", "metadata_eligible_count", "candidate_count",
        "excluded_same_video_extra_count", "logical_inventory_sha256")}, indent=2))


if __name__ == "__main__":
    main()
