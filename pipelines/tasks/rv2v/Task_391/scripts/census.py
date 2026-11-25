#!/usr/bin/env python3
"""Measure Task_391 primary-view eligibility and deterministic Reference pairing."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.pipeline import GraspPipeline, PipelineConfig  # noqa: E402
from src.pipeline.source import CandidateExclusion, prompt_for  # noqa: E402
from scripts.run_identity import write_create_only  # noqa: E402


def nullable_min(values: tuple[float | None, ...]) -> float | None:
    observed = [item for item in values if item is not None]
    return round(min(observed), 3) if observed else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    pipeline = GraspPipeline(
        PipelineConfig(
            dataset_root=args.dataset_root,
            output_root=Path("/unused/task391-census"),
            commit="0" * 40,
        )
    )
    eligible: list[dict[str, object]] = []
    exclusions: Counter[str] = Counter()
    for candidate in pipeline.candidates:
        try:
            plan = pipeline._plan(candidate)
            visibility = pipeline._visibility(candidate, plan)
            reference = pipeline.reference_for(candidate, plan, visibility)
            eligible.append(
                {
                    "candidate_ordinal": candidate.ordinal,
                    "source_id": candidate.source_id,
                    "subject": candidate.subject,
                    "sequence": candidate.sequence,
                    "sequence_index": candidate.sequence_index,
                    "primary_camera_index": candidate.camera_index,
                    "primary_camera_serial": candidate.camera_serial,
                    "reference_camera_index": reference.candidate.camera_index,
                    "reference_camera_serial": reference.candidate.camera_serial,
                    "reference_complementarity_score": round(
                        reference.complementarity_score, 9
                    ),
                    "shared_visible_distractor_ycb_ids": list(
                        reference.shared_distractor_ids
                    ),
                    "target_ycb_id": plan.target_ycb_id,
                    "target_object_name": plan.target_name,
                    "target_visual_description": (
                        visibility.target_visual_description
                    ),
                    "prompt": prompt_for(visibility),
                    "visible_distractor_ycb_ids": list(
                        visibility.visible_distractor_ids
                    ),
                    "visible_distractor_count": len(
                        visibility.visible_distractor_ids
                    ),
                    "input_hand_visible_frames": sum(visibility.hand_visible),
                    "reference_hand_visible_frames": sum(
                        reference.visibility.hand_visible
                    ),
                    "minimum_hand_selection_area_gap_pixels": nullable_min(
                        visibility.hand_selection_area_gap_pixels
                    ),
                    "reference_minimum_hand_selection_area_gap_pixels": nullable_min(
                        reference.visibility.hand_selection_area_gap_pixels
                    ),
                    "lift_motion_onset_frame": plan.lift_motion_onset_frame,
                    "max_target_displacement_m": round(
                        plan.max_target_displacement_m, 6
                    ),
                    "motion_stratum": (
                        "moderate-lift"
                        if plan.max_target_displacement_m
                        < config.MODERATE_LIFT_MAX_METERS
                        else "large-lift"
                    ),
                    "minimum_target_pixels": min(visibility.target_pixels),
                    "reference_minimum_target_pixels": min(
                        reference.visibility.target_pixels
                    ),
                    "primary_rgb_mean_range": [
                        round(visibility.rgb_mean_min, 3),
                        round(visibility.rgb_mean_max, 3),
                    ],
                    "reference_rgb_mean_range": [
                        round(reference.visibility.rgb_mean_min, 3),
                        round(reference.visibility.rgb_mean_max, 3),
                    ],
                    "primary_rgb_contrast_min": round(
                        visibility.rgb_contrast_min, 3
                    ),
                    "reference_rgb_contrast_min": round(
                        reference.visibility.rgb_contrast_min, 3
                    ),
                }
            )
        except CandidateExclusion as error:
            exclusions[error.code] += 1

    payload = {
        "schema": "task-391-reference-aware-candidate-census/1",
        "task": config.TASK_ID,
        "pipeline_version": config.PIPELINE_VERSION,
        "formal_candidate_count": 8000,
        "available_candidate_count": len(pipeline.candidates),
        "eligible_candidate_count": len(eligible),
        "eligible_sequence_count": len({item["sequence"] for item in eligible}),
        "excluded_candidate_count": sum(exclusions.values()),
        "exclusions_by_reason": dict(sorted(exclusions.items())),
        "eligible_by_target_ycb_id": dict(
            sorted(Counter(item["target_ycb_id"] for item in eligible).items())
        ),
        "eligible_by_primary_camera_index": dict(
            sorted(
                Counter(item["primary_camera_index"] for item in eligible).items()
            )
        ),
        "eligible_by_reference_camera_index": dict(
            sorted(
                Counter(item["reference_camera_index"] for item in eligible).items()
            )
        ),
        "eligible": eligible,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.report:
        write_create_only(args.report, text.encode("utf-8"))
    print(text, end="")


if __name__ == "__main__":
    main()
