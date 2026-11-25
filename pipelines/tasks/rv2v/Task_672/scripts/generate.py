#!/usr/bin/env python3
"""Generate Task 672 synchronized RV2V samples from immutable Task 628 Raw."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    TASK_ID,
    TASK_NAME,
    candidate_windows,
    encode_candidate,
)

RAW_MANIFEST_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_628_av2_3d_cuboid_annotation_data-pipeline/"
    "full_sensor_raw_manifest.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default=Path("raw"), type=Path)
    parser.add_argument("--map-root", type=Path)
    parser.add_argument("--inventory", default=Path("raw/candidate_inventory.json.gz"), type=Path)
    parser.add_argument("--output", default=Path("output"), type=Path)
    parser.add_argument("--raw-uri", default=RAW_MANIFEST_URI)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--sample-indices")
    parser.add_argument("--prototype", action="store_true")
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        parser.error("num-samples must be positive")
    if args.prototype:
        commit = subprocess.run(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    else:
        commit = resolve_clean_commit()
    candidates = candidate_windows(args.raw_root, args.inventory, args.map_root)
    if args.sample_indices:
        try:
            indices = [int(item) for item in args.sample_indices.split(",")]
        except ValueError:
            parser.error("sample-indices must contain integers")
        if sorted(set(indices)) != indices or indices[0] < 1 or indices[-1] > len(candidates):
            parser.error("sample-indices must be unique, ascending and within the census")
    else:
        indices = list(range(1, min(args.num_samples or len(candidates), len(candidates)) + 1))
    results = []
    for index in indices:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        results.append(
            encode_candidate(candidates[index - 1], args.output, sample_id, commit, args.raw_uri)
        )
    print(
        json.dumps(
            {
                "candidate_count": len(candidates),
                "selected_indices": indices,
                "generated": sum(not item["skipped"] for item in results),
                "skipped": sum(item["skipped"] for item in results),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
