#!/usr/bin/env python3
"""Freeze eight sequence-unique, coverage-diverse Gate B candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def selection_sha256(value: dict[str, Any]) -> str:
    unsigned = dict(value)
    unsigned.pop("selection_sha256", None)
    return sha256_bytes(canonical_bytes(unsigned))


def validate_selection(value: dict[str, Any]) -> None:
    if value.get("schema") != "task-391-gate-b-selection/1":
        raise ValueError("unexpected Gate B selection schema")
    if value.get("task") != "Task_391" or value.get("sample_count") != 8:
        raise ValueError("Gate B selection Task identity or sample count differs")
    selected = value.get("selected")
    ordinals = value.get("ordinals")
    if not isinstance(selected, list) or len(selected) != 8:
        raise ValueError("Gate B selection must contain eight records")
    expected_ordinals = [int(item["candidate_ordinal"]) for item in selected]
    if ordinals != expected_ordinals or len(set(expected_ordinals)) != 8:
        raise ValueError("Gate B selection ordinal binding differs")
    sequences = [str(item["sequence"]) for item in selected]
    if len(set(sequences)) != 8 or value.get("sequence_count") != 8:
        raise ValueError("Gate B selection must contain eight different sequences")
    for item in selected:
        if item["primary_camera_index"] == item["reference_camera_index"]:
            raise ValueError("Gate B Reference camera equals the primary camera")
        if len(set(item["shared_visible_distractor_ycb_ids"])) < 2:
            raise ValueError("Gate B camera pair has fewer than two shared distractors")
        if float(item["reference_complementarity_score"]) < 0.05:
            raise ValueError("Gate B Reference complementarity is below threshold")
        description = str(item["target_visual_description"])
        prompt_text = str(item["prompt"])
        expected_prompt = (
            f"Continue the scene by reaching for the {description}, "
            "grasping it, and lifting it from the table."
        )
        if prompt_text != expected_prompt:
            raise ValueError("Gate B Prompt differs from the frozen visual description")
        prompt = prompt_text.casefold()
        if any(
            token in prompt
            for token in ("left", "right", "upper", "lower", "center", "image")
        ):
            raise ValueError("Gate B Prompt contains forbidden image position")
    policy = value.get("selection_policy")
    if value.get("selection_policy_sha256") != sha256_bytes(canonical_bytes(policy)):
        raise ValueError("Gate B selection policy digest differs")
    for name in ("census_sha256", "selection_policy_sha256", "selection_sha256"):
        digest = value.get(name)
        if not isinstance(digest, str) or len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError(f"{name} must be lowercase SHA-256")
    if value["selection_sha256"] != selection_sha256(value):
        raise ValueError("Gate B selection digest differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    if args.count != 8:
        parser.error("Task_391 Gate B is frozen at exactly eight samples")

    census_bytes = args.census.read_bytes()
    census = json.loads(census_bytes)
    if census.get("schema") != "task-391-reference-aware-candidate-census/1":
        raise ValueError("unexpected census schema")
    candidates = sorted(
        census["eligible"], key=lambda item: int(item["candidate_ordinal"])
    )
    if len({item["sequence"] for item in candidates}) < args.count:
        raise ValueError("fewer than eight eligible sequences")

    selected: list[dict[str, Any]] = []
    used_sequences: set[str] = set()
    targets: set[int] = set()
    primary_cameras: set[int] = set()
    reference_cameras: set[int] = set()
    motions: set[str] = set()
    distractor_counts: set[int] = set()
    while len(selected) < args.count:
        choices = [
            item for item in candidates if item["sequence"] not in used_sequences
        ]
        if not choices:
            raise ValueError("selection exhausted before eight unique sequences")
        chosen = max(
            choices,
            key=lambda item: (
                int(item["target_ycb_id"] not in targets),
                int(item["primary_camera_index"] not in primary_cameras),
                int(item["reference_camera_index"] not in reference_cameras),
                int(item["motion_stratum"] not in motions),
                int(item["visible_distractor_count"] not in distractor_counts),
                int(item["visible_distractor_count"]),
                float(item["reference_complementarity_score"]),
                -int(item["candidate_ordinal"]),
            ),
        )
        selected.append(chosen)
        used_sequences.add(str(chosen["sequence"]))
        targets.add(int(chosen["target_ycb_id"]))
        primary_cameras.add(int(chosen["primary_camera_index"]))
        reference_cameras.add(int(chosen["reference_camera_index"]))
        motions.add(str(chosen["motion_stratum"]))
        distractor_counts.add(int(chosen["visible_distractor_count"]))

    policy = {
        "name": "task-391-gate-b-sequence-unique-greedy-coverage",
        "version": "1",
        "count": 8,
        "hard_constraints": [
            "reference-aware eligible",
            "one primary camera-view per DexYCB sequence",
            "eight different sequences",
        ],
        "greedy_priority": [
            "unseen target_ycb_id",
            "unseen primary_camera_index",
            "unseen reference_camera_index",
            "unseen motion_stratum",
            "unseen visible_distractor_count",
            "larger visible_distractor_count",
            "larger reference_complementarity_score",
            "lowest candidate_ordinal",
        ],
    }
    payload: dict[str, Any] = {
        "schema": "task-391-gate-b-selection/1",
        "task": "Task_391",
        "census_sha256": sha256_bytes(census_bytes),
        "selection_policy": policy,
        "selection_policy_sha256": sha256_bytes(canonical_bytes(policy)),
        "sample_count": len(selected),
        "ordinals": [int(item["candidate_ordinal"]) for item in selected],
        "sequence_count": len(used_sequences),
        "target_ycb_ids": sorted(targets),
        "primary_camera_indices": sorted(primary_cameras),
        "reference_camera_indices": sorted(reference_cameras),
        "motion_strata": sorted(motions),
        "selected": selected,
    }
    payload["selection_sha256"] = selection_sha256(payload)
    validate_selection(payload)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output.exists():
        observed = json.loads(args.output.read_text(encoding="utf-8"))
        validate_selection(observed)
        if observed != payload:
            raise FileExistsError("refusing to overwrite a different Gate B selection")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
