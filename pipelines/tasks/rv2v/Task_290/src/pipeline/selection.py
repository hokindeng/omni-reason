from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import (
    EXPECTED_CANDIDATES,
    EXPECTED_SCENES,
    TARGET_CAMERAS,
    candidate_ordinal,
    canonical_sample_id,
)


SELECTION_SCHEMA = "task290-rv2v-gate-b-selection/2"
SELECTION_KEYS = {
    "schema_version",
    "source_inventory",
    "formal_validation_sample_count",
    "selection_policy",
    "candidate_ordinals",
    "samples",
}
SAMPLE_KEYS = {
    "candidate_ordinal",
    "sample_id",
    "scene_id",
    "target_camera",
    "strata",
    "selection_reason",
    "viewing_cues",
}


def load_gate_b_selection(path: Path, expected_inventory_sha256: str) -> dict[str, Any]:
    payload = path.read_bytes()
    selection = json.loads(payload)
    if not isinstance(selection, dict) or set(selection) != SELECTION_KEYS:
        raise ValueError("Gate B selection has unexpected fields")
    if selection["schema_version"] != SELECTION_SCHEMA:
        raise ValueError("Gate B selection schema mismatch")
    source = selection["source_inventory"]
    if source != {
        "sha256": expected_inventory_sha256,
        "scene_count": EXPECTED_SCENES,
        "candidate_count": EXPECTED_CANDIDATES,
    }:
        raise ValueError("Gate B selection source inventory mismatch")
    if not isinstance(selection["selection_policy"], str) or not selection[
        "selection_policy"
    ].strip():
        raise ValueError("Gate B selection policy is empty")
    ordinals = selection["candidate_ordinals"]
    samples = selection["samples"]
    count = selection["formal_validation_sample_count"]
    if (
        not isinstance(count, int)
        or isinstance(count, bool)
        or count <= 0
        or not isinstance(ordinals, list)
        or not isinstance(samples, list)
        or len(ordinals) != count
        or len(samples) != count
    ):
        raise ValueError("Gate B selection count mismatch")
    if (
        any(not isinstance(value, int) or isinstance(value, bool) for value in ordinals)
        or ordinals != sorted(ordinals)
        or len(ordinals) != len(set(ordinals))
        or any(value < 0 or value >= EXPECTED_CANDIDATES for value in ordinals)
    ):
        raise ValueError("Gate B candidate ordinals are invalid")
    sample_ids: set[str] = set()
    all_targets: set[str] = set()
    complete_set_targets: set[str] = set()
    complete_set_scenes: set[str] = set()
    for expected_ordinal, sample in zip(ordinals, samples):
        if not isinstance(sample, dict) or set(sample) != SAMPLE_KEYS:
            raise ValueError("Gate B sample selection has unexpected fields")
        scene_id = sample["scene_id"]
        target_camera = sample["target_camera"]
        if (
            not isinstance(scene_id, str)
            or not scene_id.startswith("scene")
            or not scene_id.removeprefix("scene").isdigit()
            or target_camera not in TARGET_CAMERAS
        ):
            raise ValueError("Gate B sample source identity is invalid")
        ordinal = candidate_ordinal(scene_id, target_camera)
        if (
            sample["candidate_ordinal"] != expected_ordinal
            or ordinal != expected_ordinal
        ):
            raise ValueError("Gate B sample ordinal disagrees with source identity")
        if sample["sample_id"] != canonical_sample_id(expected_ordinal):
            raise ValueError("Gate B sample ID disagrees with source identity")
        strata = sample["strata"]
        cues = sample["viewing_cues"]
        if (
            not isinstance(strata, list)
            or not strata
            or any(not isinstance(value, str) or not value for value in strata)
            or len(strata) != len(set(strata))
        ):
            raise ValueError("Gate B sample strata are invalid")
        if (
            not isinstance(sample["selection_reason"], str)
            or not sample["selection_reason"].strip()
            or not isinstance(cues, list)
            or not 1 <= len(cues) <= 3
            or any(not isinstance(value, str) or not value for value in cues)
        ):
            raise ValueError("Gate B sample review guidance is invalid")
        if sample["sample_id"] in sample_ids:
            raise ValueError("Gate B selection contains duplicate sample IDs")
        sample_ids.add(sample["sample_id"])
        all_targets.add(target_camera)
        if "complete-nine-target-set" in strata:
            complete_set_targets.add(target_camera)
            complete_set_scenes.add(scene_id)
    if (
        all_targets != set(TARGET_CAMERAS)
        or complete_set_targets != set(TARGET_CAMERAS)
        or len(complete_set_scenes) != 1
    ):
        raise ValueError("Gate B selection must cover one complete nine-target set")
    return {
        "candidate_ordinals": ordinals,
        "formal_validation_sample_count": count,
        "selection_sha256": hashlib.sha256(payload).hexdigest(),
    }
