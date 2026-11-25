from __future__ import annotations

import hashlib
import json
from typing import Any

from .config import (
    DATASET,
    DATASET_REVISION,
    DATASET_SUBSET,
    DIRECTIONS,
    EPISODES,
    GARMENT_STRATA,
    HEIGHT,
    INVENTORY_SCHEMA,
    NATIVE_FPS,
    RAW_PREFIX,
    SOURCE_FRAMES,
    SOURCE_INVENTORY_SCHEMA,
    WIDTH,
)


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _without_digest(value: dict[str, Any]) -> dict[str, Any]:
    return {key: row for key, row in value.items() if key != "inventory_sha256"}


def _validate_task421_inventory(source: dict[str, Any]) -> None:
    expected = {
        "schema_version": SOURCE_INVENTORY_SCHEMA,
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "dataset_subset": DATASET_SUBSET,
        "episode_count": EPISODES,
        "source_frame_count": SOURCE_FRAMES,
        "candidate_count": EPISODES * 2,
        "native_fps": NATIVE_FPS,
    }
    for key, value in expected.items():
        if source.get(key) != value:
            raise ValueError(f"Task 421 source inventory {key} drift")
    if source.get("inventory_sha256") != canonical_sha256(_without_digest(source)):
        raise ValueError("Task 421 source inventory digest mismatch")
    if len(source.get("episodes", [])) != EPISODES:
        raise ValueError("Task 421 source inventory must contain all 1,000 episodes")
    if not source.get("raw_objects"):
        raise ValueError("Task 421 source inventory has no immutable Raw identities")
    for row in source["raw_objects"]:
        if not row.get("s3_uri", "").startswith(RAW_PREFIX):
            raise ValueError("Task 421 Raw identity is outside the admitted prefix")
        if not row.get("version_id") or not row.get("sha256") or int(row.get("bytes", 0)) <= 0:
            raise ValueError("Task 421 Raw identity is incomplete")


def build_inventory(source: dict[str, Any]) -> dict[str, Any]:
    _validate_task421_inventory(source)
    candidates: list[dict[str, Any]] = []
    for expected_episode, episode in enumerate(source["episodes"]):
        if int(episode["episode_index"]) != expected_episode:
            raise ValueError("episodes must retain dense publisher order")
        views = episode["views"]
        if set(views) != {"top", "left", "right"}:
            raise ValueError(f"episode {expected_episode} lacks one synchronized camera")
        for input_view, target_view, direction in DIRECTIONS:
            candidates.append(
                {
                    "candidate_index": len(candidates),
                    "episode_index": expected_episode,
                    "garment_stratum": episode["garment_stratum"],
                    "direction": direction,
                    "input_view": input_view,
                    "target_view": target_view,
                    "length": int(episode["length"]),
                    "fps": int(episode["fps"]),
                    "width": int(episode["width"]),
                    "height": int(episode["height"]),
                    "reference": views["top"],
                    "input": views[input_view],
                    "target": views[target_view],
                }
            )
    result: dict[str, Any] = {
        "schema_version": INVENTORY_SCHEMA,
        "inventory_scope": "complete-upstream-release",
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "dataset_subset": DATASET_SUBSET,
        "source_license": source["source_license"],
        "native_fps": NATIVE_FPS,
        "width": WIDTH,
        "height": HEIGHT,
        "episode_count": EPISODES,
        "source_frame_count": SOURCE_FRAMES,
        "candidate_count": len(candidates),
        "garment_strata": source["garment_strata"],
        "directions": {direction: EPISODES for _, _, direction in DIRECTIONS},
        "task421_inventory_sha256": source["inventory_sha256"],
        "raw_manifest_sha256": source["raw_manifest_sha256"],
        "raw_objects": source["raw_objects"],
        "candidates": candidates,
    }
    result["inventory_sha256"] = canonical_sha256(result)
    return result


def select_gate_b(inventory: dict[str, Any]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for start, stop, stratum in GARMENT_STRATA:
        midpoint = start + (stop - start) // 2
        for _, _, direction in DIRECTIONS:
            matches = [
                row for row in inventory["candidates"]
                if row["episode_index"] == midpoint and row["direction"] == direction
            ]
            if len(matches) != 1 or matches[0]["garment_stratum"] != stratum:
                raise ValueError(f"cannot select exactly one {stratum}/{direction} sample")
            selected.append(matches[0])
    if len(selected) != 8:
        raise AssertionError("Gate B must contain exactly eight samples")
    return selected


def validate_inventory(inventory: dict[str, Any]) -> None:
    if inventory.get("schema_version") != INVENTORY_SCHEMA:
        raise ValueError("wrong Task 422 inventory schema")
    if inventory.get("inventory_sha256") != canonical_sha256(_without_digest(inventory)):
        raise ValueError("Task 422 inventory digest mismatch")
    if inventory.get("candidate_count") != EPISODES * 2:
        raise ValueError("Full candidate count must equal 2,000")
    if len(inventory.get("candidates", [])) != EPISODES * 2:
        raise ValueError("Task 422 inventory is incomplete")
