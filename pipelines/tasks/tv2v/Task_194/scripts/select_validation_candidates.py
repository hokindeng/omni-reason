#!/usr/bin/env python3
"""Choose deterministic risk-stratified Task 194 Gate B candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Callable


TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import Candidate, load_candidate_inventory  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-samples", type=int, default=12)
    parser.add_argument("--maximum-samples", type=int, default=18)
    parser.add_argument("--profile", default="task-engineer")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def episode_values(candidate: Candidate, error_type: str, parameter: str) -> list[Any]:
    return [
        episode["params"][parameter]
        for episode in candidate.corruption["episodes"]
        if episode["type"] == error_type
    ]


def closest_candidate(
    candidates: list[Candidate],
    *,
    value: Callable[[Candidate], float],
    target: float,
    eligible: Callable[[Candidate], bool] = lambda _: True,
) -> Candidate:
    admitted = [candidate for candidate in candidates if eligible(candidate)]
    if not admitted:
        raise ValueError("no candidate satisfies a required Validation stratum")
    return min(
        admitted,
        key=lambda candidate: (abs(value(candidate) - target), candidate.index),
    )


def categorical_labels(candidate: Candidate) -> set[str]:
    episodes = candidate.corruption["episodes"]
    labels = {
        f"chunk-{candidate.chunk.lower().replace('_', '-')}",
        f"episode-count-{len(episodes)}",
    }
    if len(episodes) == 2:
        labels.add("error-recovery-error")
    for episode in episodes:
        error_type = episode["type"]
        labels.add(f"error-{error_type.replace('_', '-')}")
        if error_type == "lag_or_freeze":
            labels.add(f"lag-submode-{episode['params']['submode'].replace('_', '-')}")
        if error_type == "scale_distortion":
            labels.add(f"scale-branch-{episode['params']['branch']}")
    if candidate.strata_metrics["edge_clipped_frame_count"] > 0:
        labels.add("official-gt-edge-clipped")
    return labels


def numeric_goal_owners(candidates: list[Candidate]) -> dict[str, int]:
    motion_values = [
        float(candidate.strata_metrics["mean_step_motion_diagonal_ratio"])
        for candidate in candidates
    ]
    median_motion = statistics.median(motion_values)
    owners = {
        "ratio-near-30-percent": closest_candidate(
            candidates,
            value=lambda candidate: float(
                candidate.corruption["corrupted_frame_ratio"]
            ),
            target=0.30,
        ).index,
        "ratio-near-70-percent": closest_candidate(
            candidates,
            value=lambda candidate: float(
                candidate.corruption["corrupted_frame_ratio"]
            ),
            target=0.70,
        ).index,
        "target-size-small": min(
            candidates,
            key=lambda candidate: (
                candidate.strata_metrics["mean_area_ratio"],
                candidate.index,
            ),
        ).index,
        "target-size-large": max(
            candidates,
            key=lambda candidate: (
                candidate.strata_metrics["mean_area_ratio"],
                -candidate.index,
            ),
        ).index,
        "motion-ordinary": closest_candidate(
            candidates,
            value=lambda candidate: float(
                candidate.strata_metrics["mean_step_motion_diagonal_ratio"]
            ),
            target=median_motion,
        ).index,
        "motion-fast": max(
            candidates,
            key=lambda candidate: (
                candidate.strata_metrics["max_step_motion_diagonal_ratio"],
                -candidate.index,
            ),
        ).index,
    }
    edge = [
        candidate
        for candidate in candidates
        if candidate.strata_metrics["edge_clipped_frame_count"] > 0
    ]
    if edge:
        owners["edge-clipping-maximum"] = max(
            edge,
            key=lambda candidate: (
                candidate.strata_metrics["edge_clipped_frame_count"],
                -candidate.index,
            ),
        ).index
    for branch, bounds in {"shrink": (0.4, 0.7), "enlarge": (1.5, 2.5)}.items():

        def eligible(candidate: Candidate, selected_branch: str = branch) -> bool:
            return selected_branch in episode_values(
                candidate, "scale_distortion", "branch"
            )

        for boundary_name, boundary in zip(("lower", "upper"), bounds, strict=True):
            owner = closest_candidate(
                candidates,
                value=lambda candidate, selected_branch=branch, target=boundary: min(
                    (
                        float(episode["params"]["scale_factor"])
                        for episode in candidate.corruption["episodes"]
                        if episode["type"] == "scale_distortion"
                        and episode["params"]["branch"] == selected_branch
                    ),
                    key=lambda factor: abs(factor - target),
                ),
                target=boundary,
                eligible=eligible,
            )
            owners[f"scale-{branch}-{boundary_name}-boundary"] = owner.index
    return owners


def main() -> int:
    args = parse_args()
    if args.minimum_samples < 1 or args.maximum_samples < args.minimum_samples:
        raise SystemExit("sample bounds must satisfy 1 <= minimum <= maximum")
    inventory, candidates = load_candidate_inventory(
        args.source_inventory, profile=args.profile, region=args.region
    )
    labels_by_index = {
        candidate.index: categorical_labels(candidate) for candidate in candidates
    }
    numeric_owners = numeric_goal_owners(candidates)
    for label, index in numeric_owners.items():
        labels_by_index[index].add(label)
    required = {
        "chunk-train-0",
        "chunk-train-1",
        "chunk-train-2",
        "episode-count-1",
        "episode-count-2",
        "error-recovery-error",
        "error-drift",
        "error-wrong-target-jump",
        "error-lag-or-freeze",
        "error-scale-distortion",
        "error-premature-disappearance",
        "lag-submode-fixed-lag",
        "lag-submode-freeze",
        "scale-branch-shrink",
        "scale-branch-enlarge",
        "ratio-near-30-percent",
        "ratio-near-70-percent",
        "target-size-small",
        "target-size-large",
        "motion-ordinary",
        "motion-fast",
        "scale-shrink-lower-boundary",
        "scale-shrink-upper-boundary",
        "scale-enlarge-lower-boundary",
        "scale-enlarge-upper-boundary",
    }
    if any(
        candidate.strata_metrics["edge_clipped_frame_count"] > 0
        for candidate in candidates
    ):
        required.add("official-gt-edge-clipped")
        required.add("edge-clipping-maximum")
    selected: list[Candidate] = []
    uncovered = set(required)
    remaining = {candidate.index: candidate for candidate in candidates}
    while uncovered:
        winner = max(
            remaining.values(),
            key=lambda candidate: (
                len(labels_by_index[candidate.index] & uncovered),
                -candidate.index,
            ),
        )
        gained = labels_by_index[winner.index] & uncovered
        if not gained:
            raise SystemExit(f"uncovered required strata: {sorted(uncovered)}")
        selected.append(winner)
        uncovered -= gained
        del remaining[winner.index]
        if len(selected) > args.maximum_samples:
            raise SystemExit(
                f"required coverage needs more than --maximum-samples={args.maximum_samples}"
            )
    if len(selected) < args.minimum_samples:
        slots = args.minimum_samples - len(selected)
        ordered_remaining = sorted(
            remaining.values(), key=lambda candidate: candidate.index
        )
        positions = [
            int((slot + 1) * len(ordered_remaining) / (slots + 1))
            for slot in range(slots)
        ]
        selected.extend(ordered_remaining[position] for position in positions)
    selected.sort(key=lambda candidate: candidate.index)
    records = []
    for candidate in selected:
        labels = sorted(labels_by_index[candidate.index])
        records.append(
            {
                "candidate_index": candidate.index,
                "sample_id": candidate.sample_id,
                "sequence_id": candidate.sequence_id,
                "chunk": candidate.chunk,
                "window_start": candidate.window_start,
                "strata": labels,
                "selection_reason": "Deterministic greedy coverage of: "
                + ", ".join(sorted(set(labels) & required)),
                "strata_metrics": candidate.strata_metrics,
                "corruption": candidate.corruption,
                "manual_content_review": "PENDING",
            }
        )
    value = {
        "schema_version": "task194-validation-selection/1",
        "status": "PENDING_MANUAL_CONTENT_REVIEW",
        "candidate_inventory_digest": inventory["inventory_digest"],
        "full_candidate_count": len(candidates),
        "selection_method": "deterministic greedy set cover with candidate-index tie-break, followed by evenly spaced minimum-count fill",
        "required_machine_strata": sorted(required),
        "sample_count": len(records),
        "selected_indexes": [record["candidate_index"] for record in records],
        "samples": records,
    }
    value["selection_digest"] = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical_json_bytes(value))
    print(
        json.dumps(
            {
                "status": value["status"],
                "sample_count": len(records),
                "selected_indexes": value["selected_indexes"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
