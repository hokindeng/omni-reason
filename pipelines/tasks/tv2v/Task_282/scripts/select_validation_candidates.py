#!/usr/bin/env python3
"""Select eight deterministic clip samples spanning Task 282 Gate B risks."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.annotations import load_candidate_inventory
from src.pipeline.config import DEFAULT_CONFIG
from src.pipeline.models import Candidate
from src.pipeline.source import canonical_sha256


def choose(
    candidates: list[Candidate],
    used: set[int],
    *,
    key: Callable[[Candidate], object],
    predicate: Callable[[Candidate], bool] = lambda candidate: True,
) -> Candidate:
    options = [
        candidate
        for candidate in candidates
        if candidate.index not in used and predicate(candidate)
    ]
    if not options:
        raise ValueError("risk stratum has no unused eligible candidate")
    selected = min(options, key=lambda candidate: (key(candidate), candidate.index))
    used.add(selected.index)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    inventory, candidates = load_candidate_inventory(args.candidate_inventory.resolve())
    used: set[int] = set()
    clip_frame_counts = sorted(
        candidate.normalized_action_frame_count(DEFAULT_CONFIG)
        for candidate in candidates
    )
    median_clip_frames = clip_frame_counts[len(clip_frame_counts) // 2]
    p99_clip_frames = clip_frame_counts[round(0.99 * (len(clip_frame_counts) - 1))]
    specs = [
        (
            "shortest-action-complete-with-pre-context",
            choose(
                candidates,
                used,
                key=lambda item: (
                    item.normalized_action_frame_count(DEFAULT_CONFIG),
                    item.video_id,
                ),
            ),
        ),
        (
            "validation-split",
            choose(
                candidates,
                used,
                key=lambda item: item.index,
                predicate=lambda item: item.split == "validation",
            ),
        ),
        (
            "long-action-p99-first-40-frames",
            choose(
                candidates,
                used,
                key=lambda item: (
                    abs(
                        item.normalized_action_frame_count(DEFAULT_CONFIG)
                        - p99_clip_frames
                    ),
                    item.video_id,
                ),
                predicate=lambda item: (
                    item.clip_retention_policy == "first-40-normalized-frames"
                ),
            ),
        ),
        (
            "median-short-action-complete-with-pre-context",
            choose(
                candidates,
                used,
                key=lambda item: (
                    abs(
                        item.normalized_action_frame_count(DEFAULT_CONFIG)
                        - median_clip_frames
                    ),
                    item.video_id,
                ),
                predicate=lambda item: (
                    item.normalized_action_frame_count(DEFAULT_CONFIG)
                    <= DEFAULT_CONFIG.maximum_retained_clip_frames
                ),
            ),
        ),
        (
            "source-start-shifted-long-clip-context",
            choose(
                candidates,
                used,
                key=lambda item: (item.action_clip.start_seconds, item.video_id),
                predicate=lambda item: (
                    item.window_start_policy == "source-start-shifted-context-to-81"
                    and item.clip_retention_policy == "first-40-normalized-frames"
                ),
            ),
        ),
        (
            "exact-40-frame-complete-clip",
            choose(
                candidates,
                used,
                key=lambda item: (item.video_id, item.action_clip.narration_id),
                predicate=lambda item: (
                    item.normalized_action_frame_count(DEFAULT_CONFIG)
                    == DEFAULT_CONFIG.maximum_retained_clip_frames
                    and item.clip_retention_policy == "complete-clip"
                ),
            ),
        ),
        (
            "first-action-over-40-frame-cutoff",
            choose(
                candidates,
                used,
                key=lambda item: (
                    item.normalized_action_frame_count(DEFAULT_CONFIG),
                    item.video_id,
                ),
                predicate=lambda item: (
                    item.normalized_action_frame_count(DEFAULT_CONFIG)
                    > DEFAULT_CONFIG.maximum_retained_clip_frames
                    and item.clip_retention_policy == "first-40-normalized-frames"
                ),
            ),
        ),
        (
            "long-action-card-text",
            choose(
                candidates,
                used,
                key=lambda item: (
                    -len(item.action_clip.narration),
                    item.video_id,
                ),
            ),
        ),
    ]
    rows = []
    for stratum, candidate in specs:
        clip = candidate.action_clip
        rows.append(
            {
                "stratum": stratum,
                "candidate_index": candidate.index,
                "sample_id": candidate.sample_id,
                "split": candidate.split,
                "participant_id": candidate.participant_id,
                "video_id": candidate.video_id,
                "clip_index_in_video": candidate.clip_index_in_video,
                "narration_id": clip.narration_id,
                "action_start_seconds": clip.start_seconds,
                "action_stop_seconds": clip.stop_seconds,
                "normalized_action_clip_frames": (
                    candidate.normalized_action_frame_count(DEFAULT_CONFIG)
                ),
                "action_text": clip.narration,
                "action_label_characters": len(clip.narration),
                "source_window_start_seconds": candidate.window_start_seconds,
                "source_window_stop_seconds": candidate.window_stop_seconds,
                "source_window_policy": candidate.window_start_policy,
                "clip_retention_policy": candidate.clip_retention_policy,
                "retained_clip_stop_seconds": candidate.retained_clip_stop_seconds,
                "retained_action_clip_frames": candidate.retained_action_frames,
                "padding_before_seconds": candidate.padding_before_seconds,
                "padding_after_seconds": candidate.padding_after_seconds,
                "input_duration_seconds": candidate.input_duration_seconds,
                "normalized_input_frames": candidate.normalized_input_frame_count(
                    DEFAULT_CONFIG
                ),
                "source_original_video_duration_seconds": (
                    candidate.manifest_duration_seconds
                ),
                "target_output_duration_seconds": candidate.output_duration_seconds(
                    DEFAULT_CONFIG
                ),
                "inserted_freeze_seconds": DEFAULT_CONFIG.freeze_seconds,
                "source_uri": candidate.source_uri(DEFAULT_CONFIG),
            }
        )
    result = {
        "schema_version": "task282-gate-b-selection/3",
        "candidate_inventory_sha256": inventory["candidate_inventory_sha256"],
        "selection_policy": (
            "frozen deterministic clip-level split, exact 81-frame Input, 40-frame "
            "clip cutoff, source-start shifting, and card-text risks"
        ),
        "sample_count": len(rows),
        "candidate_indices": [row["candidate_index"] for row in rows],
        "samples": rows,
        "requires_complete_visual_playback": True,
    }
    result["selection_sha256"] = canonical_sha256(result)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and output.read_text(encoding="utf-8") != payload:
        raise FileExistsError(f"refusing to overwrite different selection: {output}")
    output.write_text(payload, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
