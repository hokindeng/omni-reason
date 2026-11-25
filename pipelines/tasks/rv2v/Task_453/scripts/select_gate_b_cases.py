#!/usr/bin/env python3
"""Select eight deterministic, risk-diverse Gate B cases from an inventory."""

# ruff: noqa: E402 -- the standalone script adds its pipeline root before imports.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.inventory import Candidate, load_candidate_inventory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def select(candidates: tuple[Candidate, ...]) -> list[dict[str, object]]:
    if len(candidates) < 8:
        raise ValueError("Gate B selection requires at least eight candidates")
    rules = [
        ("shortest_episode", lambda item: (item.episode_length, item.index)),
        ("longest_episode", lambda item: (-item.episode_length, item.index)),
        ("lowest_pose_change", lambda item: (item.pose_change_score, item.index)),
        ("highest_pose_change", lambda item: (-item.pose_change_score, item.index)),
        (
            "highest_translation",
            lambda item: (-item.block_translation_pixels, item.index),
        ),
        ("highest_angle", lambda item: (-item.block_angle_radians, item.index)),
        ("earliest_boundary", lambda item: (item.history_end_step, item.index)),
        (
            "latest_normalized_boundary",
            lambda item: (
                -item.history_end_step / max(1, item.episode_length - 1),
                item.index,
            ),
        ),
    ]
    selected: list[dict[str, object]] = []
    used: set[int] = set()
    for label, key in rules:
        for candidate in sorted(candidates, key=key):
            if candidate.index not in used:
                used.add(candidate.index)
                selected.append(
                    {
                        "risk_case": label,
                        "candidate_index": candidate.index,
                        "episode_index": candidate.episode_index,
                        "episode_length": candidate.episode_length,
                        "history_end_step": candidate.history_end_step,
                        "pose_change_score": candidate.pose_change_score,
                    }
                )
                break
    if len(selected) != 8:
        raise AssertionError("Gate B selector did not produce eight unique cases")
    return selected


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite selection: {args.output}")
    inventory = load_candidate_inventory(args.inventory.resolve(), purpose="validation")
    records = select(inventory.candidates)
    payload = {
        "schema_version": "task453-gate-b-selection/1",
        "candidate_inventory_sha256": inventory.digest,
        "selection_policy": "eight-deterministic-risk-strata/1",
        "selected_count": len(records),
        "selected": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
