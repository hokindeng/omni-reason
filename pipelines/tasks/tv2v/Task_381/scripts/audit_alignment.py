#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import JHMDBSource


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Decode-audit every Task 381 video/mask pair"
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    source = JHMDBSource(args.raw_root.resolve())
    candidates, inventory = source.inventory()

    def check(candidate):
        frames = source.frames(candidate)
        return candidate.video_id, len(frames), candidate.temporal_rounding

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(check, candidates))
    payload = {
        "schema": "task381-temporal-alignment-audit/1",
        "status": "PASS",
        "candidate_count": len(results),
        "decoded_frame_count": sum(item[1] for item in results),
        "nearest_rounding_count": sum(item[2] == "near" for item in results),
        "upper_bound_rounding_count": sum(item[2] == "up" for item in results),
        "source_inventory": inventory,
    }
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
