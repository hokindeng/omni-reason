#!/usr/bin/env python3
"""Generate Task 628 clips from the complete shared AV2 Sensor inventory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline.pipeline import TASK_ID, TASK_NAME, candidate_windows, encode_window

RAW_MANIFEST_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_628_av2_3d_cuboid_annotation_data-pipeline/"
    "full_sensor_raw_manifest.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default=Path("raw"), type=Path,
                        help="AV2 Sensor directory containing train/ and val/ log directories")
    parser.add_argument("--output", default=Path("output"), type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--sample-indices", help="Comma-separated one-based candidate indices from the frozen inventory")
    parser.add_argument("--window-frames", type=int, default=20)
    parser.add_argument("--inventory", default=Path("raw/candidate_inventory.json.gz"), type=Path,
                        help="Frozen complete AV2 Sensor candidate inventory")
    parser.add_argument("--raw-uri", default=RAW_MANIFEST_URI,
                        help="Verified canonical complete shared Raw S3 manifest URI")
    parser.add_argument("--prototype", action="store_true", help="Local media test; writes prototype.json instead of formal metadata")
    args = parser.parse_args()
    if args.window_frames < 2 or (args.num_samples is not None and args.num_samples < 1):
        parser.error("window-frames must be at least 2 and num-samples positive")
    commit = None if args.prototype else resolve_clean_commit(ROOT.parents[2])
    candidates = candidate_windows(args.raw_root, args.window_frames, args.inventory)
    if not candidates:
        parser.error("no complete annotated camera windows found")
    if args.sample_indices:
        try:
            indices = [int(item) for item in args.sample_indices.split(",")]
        except ValueError:
            parser.error("sample-indices must contain integers")
        if sorted(set(indices)) != indices or indices[0] < 1 or indices[-1] > len(candidates):
            parser.error("sample-indices must be unique, ascending and within the candidate range")
    else:
        indices = list(range(1, min(args.num_samples or len(candidates), len(candidates)) + 1))
    results = []
    for index in indices:
        candidate = candidates[index - 1]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        results.append(encode_window(candidate, args.output, sample_id, commit, args.raw_uri))
    print(json.dumps({"candidate_count": len(candidates), "generated": results}, indent=2))


if __name__ == "__main__":
    main()
