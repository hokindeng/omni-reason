#!/usr/bin/env python3
"""Build Task 339's pinned 50-task census and full-scope Gate B selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path[:0] = [str(REPOSITORY_ROOT), str(TASK_ROOT)]

from src.pipeline.generation import build_mapping  # noqa: E402

SOURCE_REVISION = "1287871839fae2296bc27b88a5457c3e1eba8e1f"
TASK_COUNT = 50
EPISODES_PER_TASK = 550
EPISODE_COUNT = TASK_COUNT * EPISODES_PER_TASK
REFERENCE_OFFSET = 137
SELECTED_TASK_BLOCKS = (0, 1, 2, 4, 6, 8, 10, 17, 24, 38, 41, 46)
ANOMALIES = ("speed-up", "slow-down", "pause", "mixed")

TASK_FAMILIES = (
    ("pick_bottle_upright", "pick-place"),
    ("hammer_block", "contact-tool"),
    ("arrange_colored_blocks", "multi-object-arrangement"),
    ("arrange_blocks_by_size", "multi-object-arrangement"),
    ("press_alarm_clock", "press"),
    ("press_desk_bell", "press"),
    ("pour_table_trashbin", "pour"),
    ("lift_roller", "dual-arm-lift"),
    ("handover_red_block", "handoff"),
    ("handover_microphone", "handoff"),
    ("hang_mug_on_rack", "articulated-placement"),
    ("lift_kitchen_pot", "dual-arm-lift"),
    ("place_sauce_can_near_pot", "pick-place"),
    ("place_bottle_on_pad", "pick-place"),
    ("move_playing_cards_outward", "pick-place"),
    ("place_stapler_on_mat", "pick-place"),
    ("open_laptop", "articulated-open"),
    ("open_microwave", "articulated-open"),
    ("pick_two_bottles", "dual-object"),
    ("pick_two_bottles_variant", "dual-object"),
    ("place_object_left_of_reference", "relative-placement"),
    ("place_object_right_of_reference", "relative-placement"),
    ("place_two_breads_in_basket", "multi-object-receptacle"),
    ("place_bread_in_pan", "pick-place"),
    ("place_burger_and_fries_on_tray", "multi-object-receptacle"),
    ("place_can_then_lift_basket", "container-sequence"),
    ("place_two_cans_in_box", "multi-object-receptacle"),
    ("tool_assisted_container_transfer", "tool-use"),
    ("place_two_shoes_in_box", "multi-object-receptacle"),
    ("place_cup_on_coaster", "pick-place"),
    ("orient_fan_on_mat", "oriented-placement"),
    ("place_mouse_on_mat", "pick-place"),
    ("place_object_then_move_basket", "container-sequence"),
    ("place_object_on_scale", "pick-place"),
    ("place_object_on_display_stand", "pick-place"),
    ("place_phone_on_stand", "pick-place"),
    ("place_shoe_on_mat", "pick-place"),
    ("press_stapler", "press"),
    ("place_three_bottles_in_bin", "multi-object-receptacle"),
    ("open_drawer_and_place_object", "articulated-placement"),
    ("orient_payment_sign", "oriented-placement"),
    ("scan_object", "dual-object-tool-use"),
    ("shake_bottle", "shake"),
    ("shake_bottle_horizontally", "shake"),
    ("stack_three_blocks", "multi-object-stack"),
    ("stack_two_blocks", "multi-object-stack"),
    ("stack_three_bowls", "multi-object-stack"),
    ("stack_two_bowls", "multi-object-stack"),
    ("stamp_colored_target", "contact-tool"),
    ("press_switch", "press"),
)


def selected_episode(block: int, selection_index: int) -> int:
    """Choose a stable interior episode while cycling all four anomalies."""
    base = block * EPISODES_PER_TASK
    initial = base + 137
    desired_modulo = selection_index % len(ANOMALIES)
    return initial + (desired_modulo - initial % len(ANOMALIES)) % len(ANOMALIES)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_create_only(path: Path, value: Any) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"existing output differs: {path}")
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.link(temporary, path)
    temporary.unlink()


def phase_boundaries(action: Any) -> list[int]:
    import numpy as np

    frame_count = len(action)
    if frame_count < 20:
        raise ValueError("episode is too short for five bounded phases")
    delta = np.diff(action, axis=0)
    weights = (
        np.linalg.norm(delta[:, :6], axis=1)
        + np.linalg.norm(delta[:, 7:13], axis=1)
        + 2.0 * np.abs(delta[:, [6, 13]]).sum(axis=1)
        + 1e-9
    )
    cumulative = np.cumsum(weights)
    total = float(cumulative[-1])
    if not math.isfinite(total) or total <= 0:
        raise ValueError("episode action progress is invalid")
    boundaries = [0]
    minimum = 4
    for phase_index in range(1, 5):
        raw = int(np.searchsorted(cumulative, total * phase_index / 5, side="left") + 1)
        lower = boundaries[-1] + minimum
        upper = frame_count - (5 - phase_index) * minimum
        boundaries.append(max(lower, min(raw, upper)))
    boundaries.append(frame_count)
    return boundaries


def phase_lengths(boundaries: list[int]) -> list[int]:
    return [right - left for left, right in zip(boundaries, boundaries[1:])]


def phase_l1(left: list[int], right: list[int]) -> float:
    left_total, right_total = sum(left), sum(right)
    return sum(abs(a / left_total - b / right_total) for a, b in zip(left, right))


def max_step_ok(source_count: int, output_count: int, pause_frames: int) -> bool:
    source_span = source_count - (2 if pause_frames else 1)
    output_intervals = output_count - pause_frames - 1
    return output_intervals >= 1 and math.ceil(source_span / output_intervals) <= 2


def choose_anomaly(
    target_boundaries: list[int], reference_boundaries: list[int], anomaly: str
) -> dict[str, Any]:
    target_lengths = phase_lengths(target_boundaries)
    reference_lengths = phase_lengths(reference_boundaries)
    baseline = phase_l1(target_lengths, reference_lengths)
    candidates: list[tuple[Any, ...]] = []
    for primary in range(5):
        for compensating in range(5):
            if primary == compensating:
                continue
            for delta in range(3, 13):
                output = list(target_lengths)
                if anomaly == "slow-down":
                    if output[compensating] - delta < 4:
                        continue
                    output[primary] += delta
                    output[compensating] -= delta
                else:
                    if output[primary] - delta < 4:
                        continue
                    output[primary] -= delta
                    output[compensating] += delta
                pause_phase = (primary + 2) % 5 if anomaly in {"pause", "mixed"} else None
                pause_frames = (
                    min(6, max(3, output[pause_phase] // 8))
                    if pause_phase is not None else 0
                )
                if pause_phase is not None and output[pause_phase] - pause_frames < 3:
                    continue
                if any(
                    not max_step_ok(source, emitted, pause_frames if index == pause_phase else 0)
                    for index, (source, emitted) in enumerate(zip(target_lengths, output))
                ):
                    continue
                score = phase_l1(output, reference_lengths)
                candidates.append(
                    (score, delta, primary, compensating, output, pause_phase, pause_frames)
                )
    if not candidates:
        raise ValueError("no bounded anomaly candidate")
    best = max(candidates, key=lambda item: item[:4])
    if best[0] <= baseline:
        raise ValueError("Input timing is not farther from Reference than Target")
    descriptions = {
        "speed-up": "one action phase runs too fast while another compensates",
        "slow-down": "one action phase runs too slowly while another compensates",
        "pause": "one action phase briefly pauses while nearby motion compensates",
        "mixed": "several action phases have uneven speed, including a short pause",
    }
    return {
        "input_phase_lengths": best[4],
        "pause_phase": best[5],
        "pause_frames": best[6],
        "anomaly_description": descriptions[anomaly],
        "target_reference_phase_l1": round(baseline, 9),
        "input_reference_phase_l1": round(best[0], 9),
    }


def build_inventory(tree_path: Path, local_source: Path) -> dict[str, Any]:
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    wanted = []
    for item in tree:
        relative = item.get("path", "")
        if item.get("type") != "file":
            continue
        if not (
            relative.startswith("data/")
            or relative.startswith("meta/")
            or relative.startswith("videos/observation.images.cam_high/")
        ):
            continue
        digest = (item.get("lfs") or {}).get("oid")
        if digest is None:
            local_name = {"meta/info.json": "info.json", "meta/stats.json": "stats.json"}.get(relative)
            if local_name is None:
                raise ValueError(f"unhandled non-LFS source object: {relative}")
            local_path = local_source / local_name
            if not local_path.is_file() or local_path.stat().st_size != item["size"]:
                raise ValueError(f"local source identity missing: {relative}")
            digest = sha256_file(local_path)
        wanted.append({"path": relative, "bytes": item["size"], "sha256": digest})
    wanted.sort(key=lambda item: item["path"])
    expected_count = 8 + 4 + 203
    if len(wanted) != expected_count:
        raise ValueError(f"full source object count differs: {len(wanted)}")
    return {
        "schema_version": "task-339-full-source-inventory/1",
        "dataset": "lerobot/robotwin_unified",
        "revision": SOURCE_REVISION,
        "versioned": True,
        "scope": "all 50 source task blocks and cam_high only",
        "objects": wanted,
        "object_count": len(wanted),
        "total_bytes": sum(item["bytes"] for item in wanted),
        "expected_episodes": EPISODE_COUNT,
        "license_evidence": {
            "documentation_claim": "Apache-2.0",
            "fixed_revision_card_data": None,
            "fixed_revision_license_file_present": False,
            "release_status": "blocked pending dataset-content license evidence",
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--hf-tree", type=Path, required=True)
    parser.add_argument("--inventory-output", type=Path, required=True)
    parser.add_argument("--catalog-output", type=Path, required=True)
    parser.add_argument("--selection-output", type=Path, required=True)
    parser.add_argument("--census-output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import numpy as np
    import pyarrow.parquet as pq

    if len(TASK_FAMILIES) != TASK_COUNT:
        raise ValueError("task-family catalog cardinality differs")
    episodes_path = args.source_root / "episodes.parquet"
    episodes_sha256 = sha256_file(episodes_path)
    episodes_table = pq.read_table(
        episodes_path,
        columns=[
            "episode_index", "data/file_index", "dataset_from_index", "dataset_to_index",
            "length", "tasks", "videos/observation.images.cam_high/file_index",
            "videos/observation.images.cam_high/from_timestamp",
            "videos/observation.images.cam_high/to_timestamp",
        ],
    ).to_pydict()
    if episodes_table["episode_index"] != list(range(EPISODE_COUNT)):
        raise ValueError("episode index is not the complete canonical range")
    episodes = {
        episode: {key: episodes_table[key][episode] for key in episodes_table}
        for episode in range(EPISODE_COUNT)
    }

    boundaries: dict[int, list[int]] = {}
    data_hashes = []
    integrity_failures = Counter()
    total_rows = 0
    motion_minimum = math.inf
    for file_index in range(8):
        source_path = args.source_root / f"data-{file_index:03d}.parquet"
        data_hashes.append({
            "file_index": file_index,
            "bytes": source_path.stat().st_size,
            "sha256": sha256_file(source_path),
        })
        table = pq.read_table(
            source_path,
            columns=[
                "observation.state", "action", "timestamp", "frame_index",
                "episode_index", "index", "task_index",
            ],
        )
        episode_array = np.asarray(
            table["episode_index"].combine_chunks().to_numpy(), dtype=np.int64
        )
        frame_array = np.asarray(table["frame_index"].combine_chunks().to_numpy(), dtype=np.int64)
        timestamp_array = np.asarray(table["timestamp"].combine_chunks().to_numpy(), dtype=np.float64)
        global_array = np.asarray(table["index"].combine_chunks().to_numpy(), dtype=np.int64)
        task_array = np.asarray(table["task_index"].combine_chunks().to_numpy(), dtype=np.int64)
        action_column = table["action"].combine_chunks()
        state_column = table["observation.state"].combine_chunks()
        action_array = np.asarray(action_column.values.to_numpy(), dtype=np.float32).reshape(-1, 14)
        state_array = np.asarray(state_column.values.to_numpy(), dtype=np.float32).reshape(-1, 14)
        episode_boundaries = np.flatnonzero(
            np.r_[True, episode_array[1:] != episode_array[:-1], True]
        )
        for left, right in zip(episode_boundaries[:-1], episode_boundaries[1:]):
            episode = int(episode_array[left])
            record = episodes[episode]
            segment = slice(left, right)
            length = int(right - left)
            if int(record["data/file_index"]) != file_index:
                integrity_failures["data_file_index"] += 1
            if length != int(record["length"]):
                integrity_failures["length"] += 1
            if not np.array_equal(frame_array[segment], np.arange(length)):
                integrity_failures["frame_index"] += 1
            if not np.array_equal(
                global_array[segment],
                np.arange(int(record["dataset_from_index"]), int(record["dataset_to_index"])),
            ):
                integrity_failures["global_index"] += 1
            if len(np.unique(task_array[segment])) != 1:
                integrity_failures["task_index"] += 1
            if not (
                np.isfinite(action_array[segment]).all()
                and np.isfinite(state_array[segment]).all()
                and np.isfinite(timestamp_array[segment]).all()
            ):
                integrity_failures["finite_values"] += 1
            if length > 1 and not np.all(np.diff(timestamp_array[segment]) > 0):
                integrity_failures["timestamp"] += 1
            delta = np.abs(np.diff(action_array[segment], axis=0))
            motion = float(delta[:, :6].sum() + delta[:, 7:13].sum())
            motion_minimum = min(motion_minimum, motion)
            if motion < 0.05:
                integrity_failures["minimum_motion"] += 1
            boundaries[episode] = phase_boundaries(action_array[segment])
        total_rows += len(episode_array)

    if integrity_failures or len(boundaries) != EPISODE_COUNT or total_rows != 6_075_103:
        raise ValueError(f"Full census integrity failed: {dict(integrity_failures)}")

    catalog_entries = []
    for block, (family, archetype) in enumerate(TASK_FAMILIES):
        start = block * EPISODES_PER_TASK
        catalog_entries.append({
            "task_block": block,
            "task_family_id": family,
            "action_archetype": archetype,
            "episode_start": start,
            "episode_end_inclusive": start + EPISODES_PER_TASK - 1,
            "episode_count": EPISODES_PER_TASK,
            "representative_task_text": episodes[start]["tasks"][0],
        })
    catalog = {
        "schema_version": "task-339-task-catalog/1",
        "dataset": "lerobot/robotwin_unified",
        "revision": SOURCE_REVISION,
        "task_count": TASK_COUNT,
        "episodes_per_task": EPISODES_PER_TASK,
        "episode_count": EPISODE_COUNT,
        "reference_policy": f"same task block, different episode, cyclic offset {REFERENCE_OFFSET}",
        "tasks": catalog_entries,
    }

    anomaly_counts = Counter()
    archetype_counts = Counter()
    minimum_margin = math.inf
    maximum_source_step = 0
    plans: dict[int, dict[str, Any]] = {}
    for episode in range(EPISODE_COUNT):
        block = episode // EPISODES_PER_TASK
        within = episode % EPISODES_PER_TASK
        reference = block * EPISODES_PER_TASK + (within + REFERENCE_OFFSET) % EPISODES_PER_TASK
        anomaly = ANOMALIES[episode % len(ANOMALIES)]
        plan = choose_anomaly(boundaries[episode], boundaries[reference], anomaly)
        mapping_record = {
            "target_phase_boundaries": boundaries[episode],
            "input_phase_lengths": plan["input_phase_lengths"],
            "target_frames": int(episodes[episode]["length"]),
            "pause_phase": plan["pause_phase"],
            "pause_frames": plan["pause_frames"],
        }
        mapping = build_mapping(mapping_record)
        maximum_source_step = max(
            maximum_source_step,
            max(right - left for left, right in zip(mapping, mapping[1:])),
        )
        minimum_margin = min(
            minimum_margin,
            plan["input_reference_phase_l1"] - plan["target_reference_phase_l1"],
        )
        anomaly_counts[anomaly] += 1
        archetype_counts[TASK_FAMILIES[block][1]] += 1
        if block in SELECTED_TASK_BLOCKS:
            selection_index = SELECTED_TASK_BLOCKS.index(block)
        else:
            selection_index = -1
        if selection_index >= 0 and episode == selected_episode(block, selection_index):
            plans[block] = {"reference": reference, "anomaly": anomaly, **plan}

    if len(plans) != len(SELECTED_TASK_BLOCKS) or maximum_source_step > 2:
        raise ValueError("formal selection or mapping contract differs")

    inventory = build_inventory(args.hf_tree, args.source_root)
    write_create_only(args.inventory_output, inventory)
    write_create_only(args.catalog_output, catalog)
    inventory_sha256 = sha256_file(args.inventory_output)
    catalog_sha256 = sha256_file(args.catalog_output)

    formal_validation = []
    for ordinal, block in enumerate(SELECTED_TASK_BLOCKS, 1):
        target = selected_episode(block, ordinal - 1)
        reference = plans[block]["reference"]
        target_record = episodes[target]
        reference_record = episodes[reference]
        family, archetype = TASK_FAMILIES[block]
        anomaly = plans[block]["anomaly"]
        formal_validation.append({
            "ordinal": ordinal,
            "task_block": block,
            "task_family_id": family,
            "action_archetype": archetype,
            "target_episode": target,
            "reference_episode": reference,
            "target_task_text": target_record["tasks"][0],
            "reference_task_text": reference_record["tasks"][0],
            "target_video_file": (
                "videos/observation.images.cam_high/chunk-000/"
                f"file-{int(target_record['videos/observation.images.cam_high/file_index']):03d}.mp4"
            ),
            "reference_video_file": (
                "videos/observation.images.cam_high/chunk-000/"
                f"file-{int(reference_record['videos/observation.images.cam_high/file_index']):03d}.mp4"
            ),
            "target_start_seconds": target_record[
                "videos/observation.images.cam_high/from_timestamp"
            ],
            "reference_start_seconds": reference_record[
                "videos/observation.images.cam_high/from_timestamp"
            ],
            "target_frames": int(target_record["length"]),
            "reference_frames": int(reference_record["length"]),
            "target_phase_boundaries": boundaries[target],
            "reference_phase_boundaries": boundaries[reference],
            "input_phase_lengths": plans[block]["input_phase_lengths"],
            "anomaly": anomaly,
            "anomaly_description": plans[block]["anomaly_description"],
            "pause_phase": plans[block]["pause_phase"],
            "pause_frames": plans[block]["pause_frames"],
            "strata": [
                "source:robotwin_unified", "full-scope-50-task",
                f"archetype:{archetype}", f"anomaly:{anomaly}",
            ],
        })
    selection = {
        "schema_version": "task-339-full-scope-gate-b-selection/1",
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": inventory_sha256,
        "task_catalog_sha256": catalog_sha256,
        "expected_full_units": EPISODE_COUNT,
        "selection_policy": "twelve fixed task blocks spanning action archetypes; interior offsets cycle all anomalies",
        "formal_validation": formal_validation,
    }
    write_create_only(args.selection_output, selection)

    census = {
        "schema_version": "task-339-full-scope-census/1",
        "dataset": "lerobot/robotwin_unified",
        "revision": SOURCE_REVISION,
        "source_inventory_sha256": inventory_sha256,
        "task_catalog_sha256": catalog_sha256,
        "episodes_parquet_sha256": episodes_sha256,
        "data_files": data_hashes,
        "source_task_count": TASK_COUNT,
        "episodes_per_task": EPISODES_PER_TASK,
        "candidate_episode_count": EPISODE_COUNT,
        "accepted_episode_count": EPISODE_COUNT,
        "rejected_episode_count": 0,
        "frame_count": total_rows,
        "minimum_joint_motion_l1": round(motion_minimum, 9),
        "phase_anchor_pass_count": len(boundaries),
        "same_task_distinct_reference_pass_count": EPISODE_COUNT,
        "anomaly_mapping_pass_count": EPISODE_COUNT,
        "maximum_source_step": maximum_source_step,
        "minimum_timing_distance_margin": round(minimum_margin, 9),
        "anomaly_distribution": dict(sorted(anomaly_counts.items())),
        "archetype_distribution": dict(sorted(archetype_counts.items())),
        "formal_validation_count": len(formal_validation),
        "formal_validation_task_blocks": list(SELECTED_TASK_BLOCKS),
        "license_release_gate": "BLOCKED_MISSING_DATASET_CONTENT_LICENSE_EVIDENCE",
        "pass": True,
    }
    census["census_digest"] = canonical_sha256(census)
    write_create_only(args.census_output, census)
    print(json.dumps({
        "event": "task339_full_scope_manifests_built",
        "tasks": TASK_COUNT,
        "episodes": EPISODE_COUNT,
        "formal_validation": len(formal_validation),
        "inventory_sha256": inventory_sha256,
        "catalog_sha256": catalog_sha256,
        "census_digest": census["census_digest"],
        "pass": True,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
