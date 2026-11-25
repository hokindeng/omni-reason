#!/usr/bin/env python3
"""Build Gate B v4 with source pairs screened for matching action topology."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from build_full_scope_manifests import (
    TASK_FAMILIES,
    phase_boundaries,
    write_create_only,
)
from build_obvious_gate_b_selection import choose_plan


PAIRS = (
    (6, 3573, 3612, "slow-down"),
    (2, 1251, 1253, "mixed"),
    (8, 4488, 4535, "speed-up"),
    (10, 5769, 5835, "speed-up"),
    (16, 9324, 9348, "slow-down"),
    (22, 12237, 12259, "pause"),
    (24, 13310, 13314, "pause"),
    (25, 13831, 13809, "speed-up"),
    (41, 22846, 22850, "pause"),
    (42, 23573, 23607, "slow-down"),
    (44, 24521, 24565, "mixed"),
    (46, 25582, 25632, "mixed"),
)

MAJOR_ACTIONS = {
    2: ["approach blocks", "place red", "place green", "place blue", "retract"],
    6: ["approach bin", "grasp bin", "lift and tilt", "pour contents", "return and release"],
    8: ["approach and grasp block", "lift", "handoff", "move to pad", "place and release"],
    10: ["grasp mug", "rotate mug", "place mug centrally", "regrasp", "hang mug on rack"],
    16: ["approach lid", "grasp lid", "lift lid", "settle open", "retract"],
    22: ["approach two breads", "dual grasp", "lift and transfer", "place both in basket", "release"],
    24: ["approach burger and fries", "dual grasp", "lift and transfer", "place both on tray", "release"],
    25: ["grasp can", "place can in basket", "approach basket", "lift basket", "settle"],
    41: ["grasp scanner", "grasp box", "bring objects together", "scan box", "return and release"],
    42: ["approach bottle", "grasp and lift", "shake bottle", "lower bottle", "release and retract"],
    44: ["place red centrally", "place green centrally", "place blue centrally", "stack green on red", "stack blue on green"],
    46: ["place largest bowl", "place middle bowl", "place smallest bowl", "align stack", "release and retract"],
}

MAX_DURATION_RATIO = 1.05
MAX_TRAJECTORY_RMSE = 0.12
MAX_PATH_EFFICIENCY_RATIO = 1.10
MAX_REVERSAL_COUNT_DIFFERENCE = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--base-selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def action_quality(action: Any) -> dict[str, Any]:
    import numpy as np

    count = len(action)
    positions = np.linspace(0, count - 1, 64)
    trajectory = np.stack([
        np.interp(positions, np.arange(count), action[:, joint])
        for joint in range(14)
    ], axis=1)
    delta = np.abs(np.diff(action, axis=0))
    total_variation = delta.sum(axis=0)
    action_range = np.ptp(action, axis=0)
    arm_joints = list(range(6)) + list(range(7, 13))
    path_efficiency = float(sum(
        total_variation[joint] / (action_range[joint] + 0.02)
        for joint in arm_joints
    ))
    smoothed = np.stack([
        np.convolve(action[:, joint], np.ones(9) / 9, mode="valid")
        for joint in range(14)
    ], axis=1)
    derivative = smoothed[4:] - smoothed[:-4]
    reversals = 0
    for joint in arm_joints:
        threshold = max(0.005, float(action_range[joint]) * 0.015)
        active = np.flatnonzero(np.abs(derivative[:, joint]) > threshold)
        if len(active) > 1:
            signs = np.sign(derivative[:, joint])
            reversals += int(sum(signs[active[1:]] * signs[active[:-1]] < 0))
    return {
        "trajectory": trajectory,
        "path_efficiency": path_efficiency,
        "reversal_count": reversals,
    }


def pair_quality(target: Any, reference: Any) -> dict[str, Any]:
    import numpy as np

    target_quality = action_quality(target)
    reference_quality = action_quality(reference)
    target_trajectory = target_quality.pop("trajectory")
    reference_trajectory = reference_quality.pop("trajectory")
    scale = np.maximum(
        np.maximum(np.ptp(target_trajectory, axis=0), np.ptp(reference_trajectory, axis=0)),
        0.05,
    )
    difference = (
        (target_trajectory - target_trajectory[0])
        - (reference_trajectory - reference_trajectory[0])
    ) / scale
    trajectory_rmse = float(np.sqrt(np.mean(difference ** 2)))
    duration_ratio = max(len(target) / len(reference), len(reference) / len(target))
    path_efficiency_ratio = max(
        target_quality["path_efficiency"] / reference_quality["path_efficiency"],
        reference_quality["path_efficiency"] / target_quality["path_efficiency"],
    )
    reversal_difference = abs(
        target_quality["reversal_count"] - reference_quality["reversal_count"]
    )
    passed = (
        duration_ratio <= MAX_DURATION_RATIO
        and trajectory_rmse <= MAX_TRAJECTORY_RMSE
        and path_efficiency_ratio <= MAX_PATH_EFFICIENCY_RATIO
        and reversal_difference <= MAX_REVERSAL_COUNT_DIFFERENCE
    )
    return {
        "pass": passed,
        "duration_ratio": round(duration_ratio, 6),
        "normalized_trajectory_rmse": round(trajectory_rmse, 6),
        "target_path_efficiency": round(target_quality["path_efficiency"], 6),
        "reference_path_efficiency": round(reference_quality["path_efficiency"], 6),
        "path_efficiency_ratio": round(path_efficiency_ratio, 6),
        "target_reversal_count": target_quality["reversal_count"],
        "reference_reversal_count": reference_quality["reversal_count"],
        "reversal_count_difference": reversal_difference,
        "thresholds": {
            "maximum_duration_ratio": MAX_DURATION_RATIO,
            "maximum_normalized_trajectory_rmse": MAX_TRAJECTORY_RMSE,
            "maximum_path_efficiency_ratio": MAX_PATH_EFFICIENCY_RATIO,
            "maximum_reversal_count_difference": MAX_REVERSAL_COUNT_DIFFERENCE,
        },
    }


def main() -> int:
    args = parse_args()
    import numpy as np
    import pyarrow.parquet as pq

    base = json.loads(args.base_selection.read_text(encoding="utf-8"))
    episode_table = pq.read_table(
        args.source_root / "episodes.parquet",
        columns=[
            "episode_index", "length", "tasks",
            "videos/observation.images.cam_high/file_index",
            "videos/observation.images.cam_high/from_timestamp",
            "videos/observation.images.cam_high/to_timestamp",
        ],
    ).to_pydict()
    episodes = {
        int(episode): {
            "length": int(episode_table["length"][index]),
            "task_text": episode_table["tasks"][index][0],
            "video_file": int(episode_table["videos/observation.images.cam_high/file_index"][index]),
            "from_timestamp": float(episode_table["videos/observation.images.cam_high/from_timestamp"][index]),
            "to_timestamp": float(episode_table["videos/observation.images.cam_high/to_timestamp"][index]),
        }
        for index, episode in enumerate(episode_table["episode_index"])
    }
    wanted = {episode for _, target, reference, _ in PAIRS for episode in (target, reference)}
    actions: dict[int, Any] = {}
    for file_index in range(8):
        table = pq.read_table(
            args.source_root / f"data-{file_index:03d}.parquet",
            columns=["episode_index", "action"],
        )
        episode_array = np.asarray(
            table["episode_index"].combine_chunks().to_numpy(), dtype=np.int64
        )
        action_array = np.asarray(
            table["action"].combine_chunks().values.to_numpy(), dtype=np.float32
        ).reshape(-1, 14)
        cuts = np.flatnonzero(np.r_[True, episode_array[1:] != episode_array[:-1], True])
        for left, right in zip(cuts[:-1], cuts[1:]):
            episode = int(episode_array[left])
            if episode in wanted:
                actions[episode] = action_array[left:right]
    if set(actions) != wanted:
        raise ValueError("selected action records are incomplete")

    catalog = {item["task_block"]: item for item in json.loads(
        (args.base_selection.parent / "task_catalog.json").read_text(encoding="utf-8")
    )["tasks"]}
    records = []
    relative = "videos/observation.images.cam_high/chunk-000/file-{:03d}.mp4"
    for ordinal, (block, target, reference, anomaly) in enumerate(PAIRS, 1):
        if target // 550 != block or reference // 550 != block:
            raise ValueError("fixed pair differs from declared task block")
        target_record = episodes[target]
        reference_record = episodes[reference]
        if target_record["video_file"] != reference_record["video_file"]:
            raise ValueError("v4 source pair must share one versioned MP4")
        target_boundaries = phase_boundaries(actions[target])
        reference_boundaries = phase_boundaries(actions[reference])
        quality = pair_quality(actions[target], actions[reference])
        if not quality["pass"]:
            raise ValueError(f"source pair quality failed for ordinal {ordinal}: {quality}")
        plan = choose_plan(target_boundaries, reference_boundaries, anomaly)
        plan["strength_version"] = "semantic-topology-v4"
        family, archetype = TASK_FAMILIES[block]
        if catalog[block]["task_family_id"] != family or catalog[block]["action_archetype"] != archetype:
            raise ValueError("task catalog identity differs")
        records.append({
            "ordinal": ordinal,
            "task_block": block,
            "task_family_id": family,
            "action_archetype": archetype,
            "target_episode": target,
            "reference_episode": reference,
            "target_task_text": target_record["task_text"],
            "reference_task_text": reference_record["task_text"],
            "target_video_file": relative.format(target_record["video_file"]),
            "reference_video_file": relative.format(reference_record["video_file"]),
            "target_start_seconds": target_record["from_timestamp"],
            "reference_start_seconds": reference_record["from_timestamp"],
            "target_frames": target_record["length"],
            "reference_frames": reference_record["length"],
            "target_phase_boundaries": target_boundaries,
            "reference_phase_boundaries": reference_boundaries,
            **plan,
            "source_pair_quality": quality,
            "major_action_topology": MAJOR_ACTIONS[block],
            "source_pair_screening": {
                "version": "semantic-topology-v4",
                "method": "sixteen evenly spaced source frames per episode plus 14D action-trajectory checks",
                "major_action_sequence_matches": True,
                "gratuitous_motion_observed": False,
                "independent_extra_major_action_observed": False,
                "decision": "PASS",
            },
            "strata": [
                "source:robotwin_unified", "full-scope-50-task",
                f"archetype:{archetype}", f"anomaly:{anomaly}",
                "obvious-contrast-v3", "semantic-topology-v4",
            ],
            "anomaly": anomaly,
        })
    result = {
        "schema_version": "task-339-full-scope-gate-b-selection/4",
        "source_revision": base["source_revision"],
        "source_inventory_sha256": base["source_inventory_sha256"],
        "task_catalog_sha256": base["task_catalog_sha256"],
        "expected_full_units": base["expected_full_units"],
        "selection_policy": (
            "twelve distinct task blocks with same-topology source pairs; no extra major "
            "motion; source duration, trajectory, path-efficiency, and reversal bounds; "
            "at least one second of lead, lag, or freeze in every synthetic Input"
        ),
        "supersedes_for_review": "design/gate_b_full_scope_selection_v3.json",
        "formal_validation": records,
    }
    write_create_only(args.output, result)
    print(json.dumps({
        "status": "PASS",
        "samples": len(records),
        "minimum_visible_frames": min(max(
            item["maximum_phase_boundary_shift_frames"], item["pause_frames"]
        ) for item in records),
        "maximum_duration_ratio": max(item["source_pair_quality"]["duration_ratio"] for item in records),
        "maximum_trajectory_rmse": max(item["source_pair_quality"]["normalized_trajectory_rmse"] for item in records),
        "maximum_path_efficiency_ratio": max(item["source_pair_quality"]["path_efficiency_ratio"] for item in records),
        "maximum_reversal_difference": max(item["source_pair_quality"]["reversal_count_difference"] for item in records),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
