#!/usr/bin/env python3
"""Build the one-second / roughly 2x high-contrast Gate B v3 selection."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from build_full_scope_manifests import (
    TASK_FAMILIES,
    max_step_ok,
    phase_boundaries,
    phase_l1,
    phase_lengths,
    write_create_only,
)

FPS = 30
PAUSE_FRAMES = 30
MINIMUM_MARGIN = 0.08
TARGETS = (
    (0, 386, "speed-up"),
    (6, 3530, "slow-down"),
    (2, 1274, "pause"),
    (8, 4530, "mixed"),
    (10, 5586, "speed-up"),
    (16, 9316, "slow-down"),
    (22, 12276, "pause"),
    (25, 13811, "mixed"),
    (41, 22899, "speed-up"),
    (42, 23553, "slow-down"),
    (44, 24553, "pause"),
    (46, 25441, "mixed"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--base-selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def choose_reference_and_plan(
    target: int,
    anomaly: str,
    episodes: dict[int, dict[str, Any]],
    boundaries: dict[int, list[int]],
) -> tuple[int, dict[str, Any]]:
    target_record = episodes[target]
    candidates = []
    for episode, record in episodes.items():
        if episode == target or episode not in boundaries:
            continue
        if episode // 550 != target // 550:
            continue
        if record["video_file"] != target_record["video_file"]:
            continue
        try:
            plan = choose_plan(boundaries[target], boundaries[episode], anomaly)
        except ValueError:
            continue
        candidates.append((
            record["task_text"] != target_record["task_text"],
            plan["target_reference_phase_l1"],
            -plan["timing_distance_margin"],
            episode,
            plan,
        ))
    if not candidates:
        raise ValueError(f"no same-file same-block Reference for episode {target}")
    selected = min(candidates, key=lambda item: item[:4])
    return selected[3], selected[4]


def _mapping_ok(source: list[int], output: list[int], pause_phase: int | None) -> bool:
    return all(
        max_step_ok(
            source_count,
            output_count,
            PAUSE_FRAMES if phase_index == pause_phase else 0,
        )
        for phase_index, (source_count, output_count) in enumerate(zip(source, output))
    )


def choose_plan(
    target_boundaries: list[int], reference_boundaries: list[int], anomaly: str
) -> dict[str, Any]:
    source = phase_lengths(target_boundaries)
    reference = phase_lengths(reference_boundaries)
    baseline = phase_l1(source, reference)
    candidates: list[tuple[Any, ...]] = []
    for primary in range(5):
        for compensating in range(5):
            if primary == compensating:
                continue
            pause_phases: list[int | None]
            if anomaly == "mixed":
                pause_phases = [index for index in range(5) if index not in {primary, compensating}]
            elif anomaly == "pause":
                pause_phases = [primary]
            else:
                pause_phases = [None]
            for pause_phase in pause_phases:
                output = list(source)
                if anomaly in {"speed-up", "mixed"}:
                    delta = min(60, (source[primary] - 1) // 2)
                    if delta < PAUSE_FRAMES:
                        continue
                    output[primary] -= delta
                    output[compensating] += delta
                    duration_ratio = output[primary] / source[primary]
                    if duration_ratio > 0.6:
                        continue
                elif anomaly == "slow-down":
                    delta = source[primary]
                    if not PAUSE_FRAMES <= delta <= 60:
                        continue
                    output[primary] += delta
                    output[compensating] -= delta
                    duration_ratio = output[primary] / source[primary]
                else:
                    delta = PAUSE_FRAMES
                    output[primary] += delta
                    output[compensating] -= delta
                    duration_ratio = output[primary] / source[primary]
                if min(output) < 4 or sum(output) != sum(source):
                    continue
                if pause_phase is not None and output[pause_phase] <= PAUSE_FRAMES + 1:
                    continue
                if not _mapping_ok(source, output, pause_phase):
                    continue
                score = phase_l1(output, reference)
                margin = score - baseline
                if margin < MINIMUM_MARGIN:
                    continue
                ratio_error = abs(duration_ratio - (0.5 if anomaly in {"speed-up", "mixed"} else 2.0))
                candidates.append((delta, margin, -ratio_error, primary, compensating, pause_phase, output, score, duration_ratio))
    if not candidates:
        raise ValueError(f"no one-second high-contrast plan for {source} / {anomaly}")
    delta, margin, _, primary, compensating, pause_phase, output, score, duration_ratio = max(candidates)
    input_boundaries = [0]
    for length in output:
        input_boundaries.append(input_boundaries[-1] + length)
    if anomaly == "speed-up":
        description = (
            f"action phase {primary + 1} runs at roughly double speed and builds a clear "
            f"{delta / FPS:.1f}-second lead; phase {compensating + 1} is stretched only to keep total duration unchanged"
        )
    elif anomaly == "slow-down":
        description = (
            f"action phase {primary + 1} runs at roughly half speed and builds a clear "
            f"{delta / FPS:.1f}-second lag; phase {compensating + 1} is compressed only to keep total duration unchanged"
        )
    elif anomaly == "pause":
        description = (
            f"action phase {primary + 1} ends with a clearly visible 1.0-second freeze; "
            f"phase {compensating + 1} is sped up to keep total duration unchanged"
        )
    else:
        description = (
            f"action phase {primary + 1} runs at roughly double speed, and phase "
            f"{pause_phase + 1} contains a clearly visible 1.0-second freeze; phase "
            f"{compensating + 1} keeps total duration unchanged"
        )
    focus_phases = [primary] + ([pause_phase] if anomaly == "mixed" else [])
    focus_start = min(input_boundaries[index] for index in focus_phases) / FPS
    focus_end = max(input_boundaries[index + 1] for index in focus_phases) / FPS
    return {
        "input_phase_lengths": output,
        "input_phase_boundaries": input_boundaries,
        "pause_phase": pause_phase,
        "pause_frames": PAUSE_FRAMES if pause_phase is not None else 0,
        "anomaly_description": description,
        "target_reference_phase_l1": round(baseline, 9),
        "input_reference_phase_l1": round(score, 9),
        "timing_distance_margin": round(margin, 9),
        "maximum_phase_boundary_shift_frames": max(
            abs(left - right) for left, right in zip(input_boundaries, target_boundaries)
        ),
        "primary_phase": primary,
        "compensating_phase": compensating,
        "primary_duration_ratio": round(duration_ratio, 6),
        "cumulative_lead_lag_frames": delta,
        "review_focus_phase": primary + 1,
        "review_focus_seconds": [round(focus_start, 3), round(focus_end, 3)],
        "strength_version": "obvious-contrast-v3",
    }


def main() -> int:
    args = parse_args()
    import numpy as np
    import pyarrow.parquet as pq

    base = json.loads(args.base_selection.read_text(encoding="utf-8"))
    table = pq.read_table(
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
            "length": int(table["length"][index]),
            "tasks": table["tasks"][index],
            "task_text": table["tasks"][index][0],
            "video_file": int(table["videos/observation.images.cam_high/file_index"][index]),
            "from_timestamp": float(table["videos/observation.images.cam_high/from_timestamp"][index]),
            "to_timestamp": float(table["videos/observation.images.cam_high/to_timestamp"][index]),
        }
        for index, episode in enumerate(table["episode_index"])
    }
    selected_files = {episodes[target]["video_file"] for _, target, _ in TARGETS}
    wanted = {
        episode for episode, record in episodes.items()
        if record["video_file"] in selected_files
        and episode // 550 in {block for block, _, _ in TARGETS}
    }
    boundaries: dict[int, list[int]] = {}
    for file_index in range(8):
        data = pq.read_table(
            args.source_root / f"data-{file_index:03d}.parquet",
            columns=["episode_index", "action"],
        )
        episode_array = np.asarray(data["episode_index"].combine_chunks().to_numpy(), dtype=np.int64)
        action_column = data["action"].combine_chunks()
        action_array = np.asarray(action_column.values.to_numpy(), dtype=np.float32).reshape(-1, 14)
        cuts = np.flatnonzero(np.r_[True, episode_array[1:] != episode_array[:-1], True])
        for left, right in zip(cuts[:-1], cuts[1:]):
            episode = int(episode_array[left])
            if episode in wanted:
                boundaries[episode] = phase_boundaries(action_array[left:right])
    catalog = {item["task_block"]: item for item in json.loads(
        (args.base_selection.parent / "task_catalog.json").read_text(encoding="utf-8")
    )["tasks"]}
    records = []
    for ordinal, (block, target, anomaly) in enumerate(TARGETS, 1):
        if target // 550 != block or target not in boundaries:
            raise ValueError(f"target identity differs: {target}")
        reference, plan = choose_reference_and_plan(target, anomaly, episodes, boundaries)
        target_record = episodes[target]
        reference_record = episodes[reference]
        family, archetype = TASK_FAMILIES[block]
        if catalog[block]["task_family_id"] != family or catalog[block]["action_archetype"] != archetype:
            raise ValueError("task catalog identity differs")
        relative = "videos/observation.images.cam_high/chunk-000/file-{:03d}.mp4"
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
            "target_phase_boundaries": boundaries[target],
            "reference_phase_boundaries": boundaries[reference],
            **plan,
            "strata": [
                "source:robotwin_unified", "full-scope-50-task",
                f"archetype:{archetype}", f"anomaly:{anomaly}", "obvious-contrast-v3",
            ],
            "anomaly": anomaly,
        })
    result = {
        "schema_version": "task-339-full-scope-gate-b-selection/3",
        "source_revision": base["source_revision"],
        "source_inventory_sha256": base["source_inventory_sha256"],
        "task_catalog_sha256": base["task_catalog_sha256"],
        "expected_full_units": base["expected_full_units"],
        "selection_policy": (
            "twelve fixed long-motion episodes across eleven action archetypes; at least "
            "one second of lead, lag, or freeze; roughly 2x/0.5x local speed where declared"
        ),
        "supersedes_for_review": "design/gate_b_full_scope_selection_v2.json",
        "formal_validation": records,
    }
    write_create_only(args.output, result)
    print(json.dumps({
        "status": "PASS",
        "samples": len(records),
        "task_blocks": [item[0] for item in TARGETS],
        "minimum_visible_frames": min(max(
            item["maximum_phase_boundary_shift_frames"], item["pause_frames"]
        ) for item in records),
        "minimum_margin": min(item["timing_distance_margin"] for item in records),
        "reference_source_file_count": len({item["target_video_file"] for item in records}),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
