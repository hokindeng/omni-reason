"""Derive Task 279 Full cardinality exhaustively from canonical Raw.

There is intentionally no sampling, balancing, requested-count, or limit
parameter in this module.  Every canonical source episode is evaluated against
the same source-native 3-second Input / complete semantic Target rule used by
Gate B.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .multitask_design import (
    ANNOTATION_REVISION,
    ANNOTATION_SAMPLED_FPS,
    PIPELINE_VERSION,
    PROMPT_COLOR_POLICY,
    SOURCE_REVISION,
    build_prompt,
    complete_segment_raw_window,
)


FULL_PLAN_SCHEMA = "task279-multitask-full-plan/1"
FULL_SELECTION_RULE = (
    "all-canonical-raw-semantic-segments-supporting-source-native-"
    "3s-input-and-complete-semantic-target"
)

CATEGORY_BY_FAMILY = {
    "grab_blue_tray_and_place_on_right_shelf": "mobile-placement",
    "flip_and_reinsert_test_tube_from_rack": "precision-rotation",
    "scan_package_with_gun_and_box": "tool-use",
    "transfer_test_tube_to_rack_with_arms": "bimanual-handoff",
    "wipe_beaker_with_gray_cloth_and_return_to_tray": "bimanual-cleaning",
    "sort_and_place_red_blue_blocks_on_shelf": "object-sorting",
    "stack_plates_and_place_on_shelf_with_arms": "stacking",
    "transfer_cross_and_flat_screwdrivers_to_tray_with_arms": (
        "bimanual-dual-tool-placement"
    ),
}

# Exact official strings are mapped to natural-language, phase-specific actions.
# Directory or annotation color words are deliberately not copied into Prompt.
PROMPT_ACTION_BY_SOURCE_STEP = {
    "Pick up the blue tray.": "pick up the tray from the conveyor",
    "Turn right, move forward, turn right and stop in front of the blue box.": (
        "turn and drive to the open shelf position"
    ),
    "Place the blue tray on the shelves.": (
        "place the held tray into the open position on the right shelf"
    ),
    "Move forward and stop in front of table.": (
        "drive forward and stop at the worktable"
    ),
    "Pick up the test tube, flip it, and put it down": (
        "pick up the test tube and rotate it for reinsertion into the same rack position"
    ),
    "Move forward, turn rigt and stop in front of the table with carton and scanners.": (
        "drive to the table holding the carton and handheld scanner"
    ),
    "Move forward, turn right and stop in front of the table with carton and scanners.": (
        "drive to the table holding the carton and handheld scanner"
    ),
    "Scan the QR code on the carton with a scanner.": (
        "bring the handheld scanner to the carton and scan its code"
    ),
    "Go to the lab bench.": "drive to the lab bench",
    "Pick the test tube with the left arm, hand it to the right arm, then place the test tube into the rack using the right arm.": (
        "pick up the test tube with the left arm, hand it to the right arm, and place it into the rack"
    ),
    "Go to the right workbench.": "drive to the workbench",
    "Pick up the cloth with your left arm and the beaker with your right arm. Cooperate with both arms to wipe the surface of the beaker with the cloth, then place the cloth on the left side of the table and the beaker into the tray.": (
        "pick up the cloth and beaker with both arms, wipe the beaker, and return both objects"
    ),
    "Pick up the blocks.": "pick up the two blocks",
    "Turn left, move forward, turn left and stop in front of the two blue boxes.": (
        "turn and drive to the two storage boxes"
    ),
    "Put the two blocks into the two blue boxes.": (
        "move the held blocks into their corresponding storage boxes"
    ),
    "Place the left plate in the middle, and place the right plate on the middle plate, and pick up the two plates stacked in the middle.": (
        "stack the two plates and pick up the stack"
    ),
    "Turn Left and stop in front of the blue box.": (
        "turn and stop in front of the storage box"
    ),
    "Place the two stacked plates into the blue box.": (
        "move the stacked plates into the storage box on the shelf"
    ),
    "Use your left arm to pick up the screwdriver on the left side of the table, and use your right arm to pick up the screwdriver on the right side of the table.": (
        "pick up one screwdriver with each arm"
    ),
    "Go to the shelf.": "drive to the shelf",
    "Place the screwdriver into the tray with your left arm, and place the other screwdriver into the tray with your right arm.": (
        "place one screwdriver into the tray with each arm"
    ),
}


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _mapping(record: dict[str, Any]) -> tuple[int, ...]:
    value = record.get("sampled_frame_mapping")
    if not isinstance(value, dict) or not value:
        raise ValueError("official annotation mapping is missing")
    keys = [str(index) for index in range(len(value))]
    if list(value) != keys or not all(isinstance(value[key], int) for key in keys):
        raise ValueError("official annotation mapping is not canonical")
    result = tuple(value[key] for key in keys)
    if tuple(sorted(result)) != result or len(set(result)) != len(result):
        raise ValueError("official annotation mapping is not strictly increasing")
    return result


def _source_relative_path(item: dict[str, Any]) -> str:
    value = str(item["relative_path"])
    marker = f"/{SOURCE_REVISION}/"
    if marker in value:
        value = value.split(marker, 1)[1]
    if not value.startswith("data/agilex_mobile/"):
        raise ValueError("canonical source path is outside the pinned data tree")
    return value


def _annotation_relative_path(record: dict[str, Any]) -> str:
    value = str(record["meta"]["relative_path"])
    return value.removeprefix("data/")


def _candidate_id(index: int) -> str:
    return (
        "Task_279_multiview_state_conditioned_robot_operation_continuation_"
        f"{index:09d}"
    )


def derive_full_plan(
    *,
    source_objects: list[dict[str, Any]],
    annotation_objects: dict[str, dict[str, Any]],
    annotation_directory: Path,
    raw_inventory_sha256: str,
) -> dict[str, Any]:
    """Return the complete deterministic Full plan for the supplied Raw set."""

    if not raw_inventory_sha256 or len(raw_inventory_sha256) != 64:
        raise ValueError("exact canonical Raw inventory digest is required")
    if set(annotation_objects) != set(CATEGORY_BY_FAMILY):
        raise ValueError("annotation inventory must cover every canonical task family")

    records_by_family: dict[str, dict[str, dict[str, Any]]] = {}
    for family in sorted(CATEGORY_BY_FAMILY):
        path = annotation_directory / f"{family}.json"
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"annotation is not a list: {family}")
        by_id = {
            str(record["id"]): record
            for record in records
            if isinstance(record, dict) and isinstance(record.get("id"), str)
        }
        if len(by_id) != len(records):
            raise ValueError(f"annotation episode ids are not unique: {family}")
        records_by_family[family] = by_id

    normalized_sources: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for item in source_objects:
        relative_path = _source_relative_path(item)
        parts = relative_path.split("/")
        family = parts[2]
        if family not in CATEGORY_BY_FAMILY:
            raise ValueError(f"canonical source family has no prompt policy: {family}")
        if relative_path in seen_paths:
            raise ValueError("canonical source inventory contains a duplicate path")
        seen_paths.add(relative_path)
        normalized_sources.append({**item, "source_relative_path": relative_path})
    normalized_sources.sort(
        key=lambda item: (str(item["source_relative_path"]), str(item["episode_id"]))
    )

    provisional: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    source_episode_counts: Counter[str] = Counter()
    official_segment_counts: Counter[str] = Counter()
    eligible_segment_counts: Counter[str] = Counter()

    for source in normalized_sources:
        relative_path = source["source_relative_path"]
        family = relative_path.split("/")[2]
        episode_id = str(source["episode_id"])
        source_episode_counts[family] += 1
        record = records_by_family[family].get(episode_id)
        if record is None:
            raise ValueError(
                f"canonical source has no official annotation: {episode_id}"
            )
        if _annotation_relative_path(record) != relative_path.removeprefix("data/"):
            raise ValueError(f"source and annotation paths disagree: {episode_id}")
        meta = record.get("meta")
        segments = record.get("segments")
        if not isinstance(meta, dict) or not isinstance(segments, list):
            raise ValueError(f"official record is incomplete: {episode_id}")
        mapping = _mapping(record)
        source_fps = float(meta["fps"])
        trajectory_length = int(meta["trajectory_length"])
        for segment_ordinal, segment in enumerate(segments):
            official_segment_counts[family] += 1
            step = str(segment["step_description"]).strip()
            prompt_action = PROMPT_ACTION_BY_SOURCE_STEP.get(step)
            if prompt_action is None:
                raise ValueError(f"official step has no exact Prompt mapping: {step}")
            split_sampled = int(segment["start_frame"])
            segment_stop_sampled = int(segment["end_frame"]) + 1
            try:
                input_raw, target_raw, state_raw = complete_segment_raw_window(
                    sampled_mapping=mapping,
                    split_sampled=split_sampled,
                    segment_stop_sampled=segment_stop_sampled,
                    source_fps=source_fps,
                    trajectory_length=trajectory_length,
                )
            except ValueError as error:
                exclusions.append(
                    {
                        "episode_id": episode_id,
                        "task_family": family,
                        "segment_ordinal": segment_ordinal,
                        "source_step_description": step,
                        "reason": str(error),
                    }
                )
                continue
            segment_stop_raw = (
                mapping[segment_stop_sampled]
                if segment_stop_sampled < len(mapping)
                else trajectory_length
            )
            if (
                target_raw[0] != mapping[split_sampled]
                or target_raw[-1] + 1 != segment_stop_raw
            ):
                exclusions.append(
                    {
                        "episode_id": episode_id,
                        "task_family": family,
                        "segment_ordinal": segment_ordinal,
                        "source_step_description": step,
                        "reason": "Target does not cover the complete semantic segment",
                    }
                )
                continue
            eligible_segment_counts[family] += 1
            provisional.append(
                {
                    "task_family": family,
                    "risk_stratum": CATEGORY_BY_FAMILY[family],
                    "episode_id": episode_id,
                    "segment_ordinal": segment_ordinal,
                    "source_step_description": step,
                    "prompt_action": prompt_action,
                    "prompt": build_prompt(prompt_action),
                    "source_relative_path": relative_path,
                    "source_size_bytes": int(source["size_bytes"]),
                    "source_sha256": str(source["sha256"]),
                    "annotation_relative_path": str(
                        annotation_objects[family]["relative_path"]
                    ),
                    "annotation_size_bytes": int(
                        annotation_objects[family]["size_bytes"]
                    ),
                    "annotation_sha256": str(annotation_objects[family]["sha256"]),
                    "source_fps": source_fps,
                    "trajectory_length": trajectory_length,
                    "annotation_boundary_sampled_index": split_sampled,
                    "semantic_segment_sampled_range": [
                        split_sampled,
                        segment_stop_sampled,
                    ],
                    "input_source_raw_range": [input_raw[0], input_raw[-1] + 1],
                    "target_source_raw_range": [target_raw[0], target_raw[-1] + 1],
                    "state_raw_index": state_raw,
                }
            )

    provisional.sort(
        key=lambda item: (
            item["task_family"],
            item["episode_id"],
            item["segment_ordinal"],
        )
    )
    candidates = [
        {"index": index, "sample_id": _candidate_id(index), **item}
        for index, item in enumerate(provisional)
    ]
    family_summary = [
        {
            "task_family": family,
            "source_episode_count": source_episode_counts[family],
            "official_segment_count": official_segment_counts[family],
            "eligible_segment_count": eligible_segment_counts[family],
        }
        for family in sorted(CATEGORY_BY_FAMILY)
    ]
    plan: dict[str, Any] = {
        "schema_version": FULL_PLAN_SCHEMA,
        "task": {
            "id": "Task_279",
            "name": "multiview_state_conditioned_robot_operation_continuation",
        },
        "pipeline_version": PIPELINE_VERSION,
        "source_revision": SOURCE_REVISION,
        "annotation_revision": ANNOTATION_REVISION,
        "raw_inventory_sha256": raw_inventory_sha256,
        "selection_rule": FULL_SELECTION_RULE,
        "selection_parameters": {
            "annotation_sampled_fps": ANNOTATION_SAMPLED_FPS,
            "input_seconds": 3.0,
            "target_duration": "complete-selected-semantic-segment",
            "output_fps": "source-native",
            "target_must_exactly_cover_selected_semantic_segment": True,
            "sample_limit": None,
            "balancing_cap": None,
            "prompt_color_policy": PROMPT_COLOR_POLICY,
        },
        "source_episode_count": len(normalized_sources),
        "source_bytes": sum(int(item["size_bytes"]) for item in normalized_sources),
        "official_segment_count": sum(official_segment_counts.values()),
        "structural_exclusion_count": len(exclusions),
        "expected_full_units": len(candidates),
        "expected_full_units_derivation": (
            "complete canonical Raw episode inventory evaluated exhaustively; "
            "one Full unit per semantic segment satisfying the frozen window rule"
        ),
        "family_summary": family_summary,
        "exclusions": exclusions,
        "candidates": candidates,
        "valid": True,
    }
    plan["full_plan_sha256"] = canonical_sha256(plan)
    return plan


def validate_full_plan(plan: dict[str, Any]) -> None:
    digest_input = dict(plan)
    digest = digest_input.pop("full_plan_sha256", None)
    parameters = plan.get("selection_parameters", {})
    if (
        plan.get("schema_version") != FULL_PLAN_SCHEMA
        or plan.get("pipeline_version") != PIPELINE_VERSION
        or plan.get("source_revision") != SOURCE_REVISION
        or plan.get("annotation_revision") != ANNOTATION_REVISION
        or plan.get("selection_rule") != FULL_SELECTION_RULE
        or plan.get("valid") is not True
        or plan.get("expected_full_units") != len(plan.get("candidates", []))
        or parameters.get("input_seconds") != 3.0
        or parameters.get("target_duration")
        != "complete-selected-semantic-segment"
        or parameters.get("target_must_exactly_cover_selected_semantic_segment")
        is not True
        or parameters.get("sample_limit") is not None
        or parameters.get("balancing_cap") is not None
        or digest != canonical_sha256(digest_input)
    ):
        raise ValueError("Full plan does not satisfy the exhaustive v0.7 contract")
