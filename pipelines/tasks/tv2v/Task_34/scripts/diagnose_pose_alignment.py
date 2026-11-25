#!/usr/bin/env python3
"""Report sealed RTMPose track diagnostics for exact Penn source-window IDs."""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from rtmlib import RTMPose  # noqa: E402

from src.pipeline import config as defaults  # noqa: E402
from src.pipeline.pipeline import (  # noqa: E402
    _decode_frame,
    _prepare_rtmpose_window_track,
    _verify_pose_runtime,
    enumerate_candidates,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-window-id", action="append", required=True)
    args = parser.parse_args()
    estimator = RTMPose(
        defaults.RTMPOSE_MODEL_URL,
        model_input_size=defaults.RTMPOSE_INPUT_SIZE,
        backend="onnxruntime",
        device="cpu",
    )
    runtime = _verify_pose_runtime(estimator)
    with tarfile.open(args.archive, "r:gz") as archive:
        candidates = {item.source_id: item for item in enumerate_candidates(archive)}
        missing = set(args.source_window_id) - set(candidates)
        if missing:
            raise ValueError(f"source windows are not in the selected census: {sorted(missing)}")
        report = {}
        for source_window_id in args.source_window_id:
            candidate = candidates[source_window_id]
            first = _decode_frame(archive, candidate.frame_names[0])
            _, track_valid, stats = _prepare_rtmpose_window_track(
                archive, candidate, estimator, first
            )
            report[source_window_id] = {
                "frame_count": candidate.frame_count,
                "active_frame_count": int(track_valid.any(axis=1).sum()),
                "stable_joint_count": stats["sequence_stable_joint_count"],
                "fixed_orientation_degrees": stats[
                    "sequence_fixed_model_orientation_degrees"
                ],
                "orientation_candidates": stats[
                    "rtmpose_orientation_candidate_degrees"
                ],
                "camera_cuts_zero_based": stats[
                    "sequence_shot_boundaries_zero_based"
                ],
                "median_anchor_error_diagonal_fraction": stats[
                    "rtmpose_median_official_visible_anchor_error_diagonal_fraction"
                ],
                "joint_step_p95_diagonal_fraction": stats[
                    "rtmpose_joint_step_percentile_95_diagonal_fraction"
                ],
                "joint_step_max_diagonal_fraction": stats[
                    "rtmpose_joint_step_maximum_diagonal_fraction"
                ],
            }
    print(json.dumps({"runtime": runtime, "windows": report}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
