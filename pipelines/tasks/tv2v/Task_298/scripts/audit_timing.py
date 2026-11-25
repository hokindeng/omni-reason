#!/usr/bin/env python3
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import sys
from pathlib import Path

import boto3
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import MIN_INPUT_SECONDS, MIN_TARGET_SECONDS, REGION  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    download_cached,
    load_manifest,
    resolve_candidate,
)
from src.pipeline.timing import detect_motion_onset  # noqa: E402


SOURCE_PLAYBACK_FPS = 60.0


def stratified_indices(complete_indices: list[int], sample_size: int) -> list[int]:
    if sample_size <= 0 or sample_size > len(complete_indices):
        raise ValueError("sample_size must be within the complete manifest population")
    positions = np.linspace(0, len(complete_indices) - 1, sample_size, dtype=int)
    return [complete_indices[int(position)] for position in positions]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit ready-state timing on a deterministic cross-manifest DROID sample"
    )
    parser.add_argument("--sample-size", type=int, default=240)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name=REGION)
    manifest = load_manifest(s3)
    complete = [
        index for index, record in enumerate(manifest["manifest"])
        if record.get("files") == 5
    ]
    selected = stratified_indices(complete, args.sample_size)
    minimum_input_frames = int(np.ceil(MIN_INPUT_SECONDS * SOURCE_PLAYBACK_FPS))
    minimum_target_frames = int(np.ceil(MIN_TARGET_SECONDS * SOURCE_PLAYBACK_FPS))

    def inspect(manifest_index: int) -> dict[str, object]:
        try:
            candidate = resolve_candidate(s3, manifest, manifest_index * 2)
            trajectory = download_cached(
                s3,
                candidate.trajectory_key,
                candidate.raw_objects["trajectory"]["version_id"],
                args.cache_root,
            )
            length, onset = detect_motion_onset(trajectory)
            estimated_video_frames = length - 1
            target_frames = estimated_video_frames - onset
            fixed_input_frames = minimum_input_frames
            return {
                "manifest_index": manifest_index,
                "lab": candidate.lab,
                "motion_onset_index": onset,
                "trajectory_length": length,
                "estimated_target_frames": estimated_video_frames - fixed_input_frames,
                "passes_frame_screen": (
                    estimated_video_frames - fixed_input_frames >= minimum_target_frames
                ),
            }
        except Exception as error:
            return {
                "manifest_index": manifest_index,
                "error": type(error).__name__,
                "detail": str(error),
                "passes_frame_screen": False,
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(inspect, selected))
    passed = [record for record in records if record["passes_frame_screen"]]
    onset_values = [int(record["motion_onset_index"]) for record in records
                    if "motion_onset_index" in record]
    lab_totals = collections.Counter(str(record.get("lab", "unknown")) for record in records)
    lab_passes = collections.Counter(str(record["lab"]) for record in passed)
    result = {
        "schema": "task298-timing-audit/1",
        "sampling": "linspace_over_complete_manifest_indices",
        "complete_manifest_population": len(complete),
        "sample_size": len(records),
        "source_playback_fps_assumption": SOURCE_PLAYBACK_FPS,
        "minimum_input_frames": minimum_input_frames,
        "minimum_target_frames": minimum_target_frames,
        "frame_screen_passes": len(passed),
        "frame_screen_rate": len(passed) / len(records),
        "onset_frame_quantiles": {
            str(quantile): float(np.quantile(onset_values, quantile))
            for quantile in (0.0, 0.25, 0.5, 0.75, 1.0)
        } if onset_values else {},
        "by_lab": {
            lab: {"audited": lab_totals[lab], "passed": lab_passes[lab]}
            for lab in sorted(lab_totals)
        },
        "records": records,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
