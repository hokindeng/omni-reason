#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.sources import discover_candidates_with_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit frozen Task 439 Raw water archive")
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()
    archive, candidates, discovery = discover_candidates_with_report(args.raw_dir)
    with ZipFile(archive) as zf:
        corrupt = zf.testzip()
    if corrupt is not None:
        raise ValueError(f"corrupt ZIP member: {corrupt}")
    result = {
        "schema": "task439-raw-audit/1",
        "archive": archive.name,
        "candidate_count": len(candidates),
        "source_water_trial_count": discovery["source_water_trial_count"],
        "maximum_sensor_edge_hold_ms": discovery["maximum_sensor_edge_hold_ms"],
        "excluded": discovery["excluded"],
        "cup_counts": dict(sorted(Counter(item.cup_id for item in candidates).items())),
        "receiver_counts": dict(sorted(Counter(item.container_id for item in candidates).items())),
        "unique_source_ids": len({item.public_source_id for item in candidates}),
        "zip_integrity": "PASS",
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
