#!/usr/bin/env python3
"""Generate Task 629 five-second clips from the shared AV2 Sensor Raw data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import resolve_clean_commit
from src.pipeline.pipeline import (
    CandidateIneligible,
    TASK_ID,
    TASK_NAME,
    WINDOW_FRAMES,
    candidate_windows,
    encode_window,
)

RAW_MANIFEST_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_628_av2_3d_cuboid_annotation_data-pipeline/"
    "full_sensor_raw_manifest.json"
)


def parse_indices(value: str, candidate_count: int) -> list[int]:
    try:
        indices = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("sample-indices must contain integers") from error
    if not indices or sorted(set(indices)) != indices or indices[0] < 1 or indices[-1] > candidate_count:
        raise argparse.ArgumentTypeError(
            "sample-indices must be unique, ascending and within the candidate range"
        )
    return indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default=Path("raw"), type=Path)
    parser.add_argument("--output", default=Path("output"), type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--sample-indices", help="Comma-separated one-based temporal-candidate indices")
    parser.add_argument("--window-frames", type=int, default=WINDOW_FRAMES)
    parser.add_argument(
        "--inventory",
        default=Path("raw/task629_candidate_inventory.json.gz"),
        type=Path,
        help="Task 629 50-frame read-only candidate inventory",
    )
    parser.add_argument("--raw-uri", default=RAW_MANIFEST_URI)
    parser.add_argument(
        "--prototype",
        action="store_true",
        help="Local media test; writes prototype.json instead of formal metadata",
    )
    args = parser.parse_args()
    if args.window_frames != WINDOW_FRAMES:
        parser.error("Task 629 requires --window-frames 50")
    if args.num_samples is not None and args.num_samples < 1:
        parser.error("num-samples must be positive")
    commit = None if args.prototype else resolve_clean_commit(ROOT.parents[2])
    candidates = candidate_windows(args.raw_root, args.window_frames, args.inventory)
    if not candidates:
        parser.error("no complete 50-frame annotated ring-camera windows found")
    explicit = args.sample_indices is not None
    indices = (
        parse_indices(args.sample_indices, len(candidates))
        if explicit
        else list(range(1, len(candidates) + 1))
    )
    requested = len(indices) if explicit else (args.num_samples or len(indices))
    generated = []
    rejected = []
    for index in indices:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        try:
            generated.append(
                encode_window(candidates[index - 1], args.output, sample_id, commit, args.raw_uri)
            )
        except CandidateIneligible as error:
            if explicit:
                raise
            rejected.append({"index": index, "reason": str(error)})
            continue
        if len(generated) == requested:
            break
    if len(generated) != requested:
        parser.error(f"only {len(generated)} of {requested} requested eligible samples were found")
    print(
        json.dumps(
            {
                "temporal_candidate_count": len(candidates),
                "generated": generated,
                "rejected_before_selection": rejected,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
