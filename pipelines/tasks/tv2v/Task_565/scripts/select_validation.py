#!/usr/bin/env python3
"""Freeze the 12-sample Task_565 Gate B risk selection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import CENSUS_SHA256, TASK_ID, TASK_NAME
from src.pipeline.selection import select_validation_records
from src.pipeline.source import load_census


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing selection report")
    samples = select_validation_records(load_census(args.census))
    report = {
        "schema_version": "task565-validation-selection/1",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "source_census_sha256": CENSUS_SHA256,
        "sample_count": len(samples),
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
