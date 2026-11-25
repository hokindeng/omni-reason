#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.raw import stage_sequence  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--sequence", action="append", required=True)
    args = parser.parse_args()

    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    records = {row["sequence"]: row for row in inventory["records"]}
    unknown = sorted(set(args.sequence) - set(records))
    if unknown:
        parser.error(f"unknown sequence(s): {', '.join(unknown)}")
    results = [
        stage_sequence(records[sequence], args.raw_root)
        for sequence in args.sequence
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
