#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.inventory import write_inventory  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory all acquired official RVSD splits")
    parser.add_argument("source_root", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=TASK_ROOT / "verification" / "source_inventory.json",
    )
    args = parser.parse_args()
    result = write_inventory(args.source_root, args.output)
    print(
        f"PASS candidates={result['candidate_count']} "
        f"excluded={result['excluded_count']} "
        f"frame_pairs={result['frame_pair_count']} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
