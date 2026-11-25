"""Analyze selected official scenes for a risk-stratified Gate B choice."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
sys.path.insert(0, str(ROOT))

from src.pipeline.inventory import (
    Candidate,
    inventory_digest,
    load_inventory,
    verify_local_source,
)
from src.pipeline.waymo_reader import analyze_segment

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def analyze_candidate(work: tuple[Path, Candidate]) -> dict[str, object]:
    raw_root, candidate = work
    analysis = analyze_segment(verify_local_source(candidate, raw_root))
    if analysis.context_name != candidate.segment_id:
        raise ValueError(f"source context mismatch at ordinal {candidate.ordinal}")
    box_areas = []
    clipped_projection_annotations = 0
    near_threshold_annotations = 0
    mixed_state_frames = 0
    max_visible_vehicles = 0
    overlap_pair_frames = 0
    max_overlapping_pairs = 0
    track_states: dict[str, list[bool]] = {}
    for frame_annotations in analysis.annotations_by_frame:
        max_visible_vehicles = max(max_visible_vehicles, len(frame_annotations))
        states = {annotation.moving for annotation in frame_annotations}
        if states == {False, True}:
            mixed_state_frames += 1
        frame_overlap_pairs = 0
        for index, annotation in enumerate(frame_annotations):
            box = annotation.box
            area = box.length * box.width
            box_areas.append(area)
            left = box.center_x - box.length / 2.0
            right = box.center_x + box.length / 2.0
            top = box.center_y - box.width / 2.0
            bottom = box.center_y + box.width / 2.0
            if (
                left <= 0
                or top <= 0
                or right >= analysis.width - 1
                or bottom >= analysis.height - 1
            ):
                clipped_projection_annotations += 1
            if abs(annotation.speed_mps - 0.5) <= 0.2:
                near_threshold_annotations += 1
            track_states.setdefault(annotation.track_id, []).append(annotation.moving)
            for other in frame_annotations[index + 1 :]:
                other_left = other.box.center_x - other.box.length / 2.0
                other_right = other.box.center_x + other.box.length / 2.0
                other_top = other.box.center_y - other.box.width / 2.0
                other_bottom = other.box.center_y + other.box.width / 2.0
                if (
                    min(right, other_right) > max(left, other_left)
                    and min(bottom, other_bottom) > max(top, other_top)
                ):
                    frame_overlap_pairs += 1
        overlap_pair_frames += frame_overlap_pairs
        max_overlapping_pairs = max(max_overlapping_pairs, frame_overlap_pairs)
    state_transition_tracks = sum(
        any(left != right for left, right in pairwise(states))
        for states in track_states.values()
    )
    has_rendered_vehicle_annotations = analysis.annotated_vehicle_frames > 0
    return {
        "ordinal": candidate.ordinal,
        "split": candidate.split,
        "segment_id": candidate.segment_id,
        "source_bytes": candidate.size,
        "frame_count": analysis.frame_count,
        "width": analysis.width,
        "height": analysis.height,
        "unique_vehicle_tracks": analysis.unique_vehicle_tracks,
        "annotated_vehicle_frames": analysis.annotated_vehicle_frames,
        "has_rendered_vehicle_annotations": has_rendered_vehicle_annotations,
        "stationary_annotations": analysis.stationary_annotations,
        "moving_annotations": analysis.moving_annotations,
        "stationary_fraction": (
            analysis.stationary_annotations / analysis.annotated_vehicle_frames
            if has_rendered_vehicle_annotations
            else None
        ),
        "mixed_state_frames": mixed_state_frames,
        "state_transition_tracks": state_transition_tracks,
        "near_threshold_annotations_0_3_to_0_7_mps": near_threshold_annotations,
        "max_visible_vehicles_per_frame": max_visible_vehicles,
        "minimum_rendered_projected_box_area_px2": (
            min(box_areas) if box_areas else None
        ),
        "official_vehicle_projections": analysis.official_vehicle_projections,
        "ignored_distant_vehicle_projections": (
            analysis.ignored_distant_vehicle_projections
        ),
        "ignored_overlapping_vehicle_projections": (
            analysis.ignored_overlapping_vehicle_projections
        ),
        "clipped_projection_annotations": clipped_projection_annotations,
        "overlapping_projection_pairs": overlap_pair_frames,
        "max_overlapping_projection_pairs_per_frame": max_overlapping_pairs,
        "ignored_nonvehicle_projections": analysis.ignored_nonvehicle_projections,
        "ignored_nonvehicle_type_counts": analysis.ignored_nonvehicle_type_counts,
        "speed_source_counts": analysis.speed_source_counts,
        "annotation_sha256": analysis.annotation_digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--ordinals", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not COMMIT_RE.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full lowercase Git SHA")
    head = subprocess.check_output(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPOSITORY_ROOT),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        text=True,
    )
    if head != args.expected_commit or dirty:
        raise SystemExit("candidate analysis requires the exact clean producing commit")
    ordinals = [int(value) for value in args.ordinals.split(",")]
    if not ordinals or len(ordinals) != len(set(ordinals)):
        parser.error("--ordinals must be non-empty and unique")
    if args.workers < 1 or args.workers > 8:
        parser.error("--workers must be between 1 and 8")

    inventory_payload = json.loads(args.source_inventory.read_text(encoding="utf-8"))
    candidates = load_inventory(args.source_inventory, require_complete_scope=True)
    if any(value < 0 or value >= len(candidates) for value in ordinals):
        parser.error("--ordinals contains an out-of-range value")

    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    work = [(args.raw_root, candidates[ordinal]) for ordinal in ordinals]
    records = []

    def append_checkpoint(record: dict[str, object]) -> None:
        records.append(record)
        checkpoint = {
            "schema_version": "task252-candidate-analysis/1",
            "status": "IN_PROGRESS",
            "expected_commit": args.expected_commit,
            "source_inventory_sha256": inventory_digest(inventory_payload),
            "requested_ordinals": ordinals,
            "completed_count": len(records),
            "records": records,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")

    if args.workers == 1:
        for record in map(analyze_candidate, work):
            append_checkpoint(record)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for record in executor.map(analyze_candidate, work, chunksize=1):
                append_checkpoint(record)

    report = {
        "schema_version": "task252-candidate-analysis/1",
        "status": "PASS",
        "expected_commit": args.expected_commit,
        "source_inventory_sha256": inventory_digest(inventory_payload),
        "requested_ordinals": ordinals,
        "completed_count": len(records),
        "records": records,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "completed_count": len(records),
                "source_inventory_sha256": report["source_inventory_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
