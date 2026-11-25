"""Task_391 reference-guided, language-grounded DexYCB continuation pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config
from .contracts import publish_sample
from .source import (
    Candidate,
    CandidateExclusion,
    ReferenceSelection,
    SequencePlan,
    Visibility,
    analyze_sequence,
    camera_visibility,
    choose_reference,
    dataset_split,
    enumerate_candidates,
    prompt_for,
)


@dataclass(frozen=True)
class PipelineConfig:
    dataset_root: Path
    output_root: Path
    commit: str
    num_samples: int | None = None
    ordinals: tuple[int, ...] | None = None
    selection_sha256: str | None = None
    generation_run_id: str | None = None
    run_registration_sha256: str | None = None


class GraspPipeline:
    def __init__(self, values: PipelineConfig):
        if values.num_samples is not None and values.ordinals is not None:
            raise ValueError("num_samples and ordinals are mutually exclusive")
        if values.num_samples is not None and values.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        for name, value in (
            ("selection_sha256", values.selection_sha256),
            ("generation_run_id", values.generation_run_id),
            ("run_registration_sha256", values.run_registration_sha256),
        ):
            if value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"{name} must be lowercase SHA-256")
        self.values = values
        self.candidates = enumerate_candidates(values.dataset_root)
        self._plans: dict[Path, SequencePlan | CandidateExclusion] = {}
        self._visibilities: dict[str, Visibility | CandidateExclusion] = {}

    def _selected(self) -> tuple[Candidate, ...]:
        if self.values.ordinals is not None:
            requested = set(self.values.ordinals)
            if (
                len(requested) != len(self.values.ordinals)
                or min(requested, default=1) <= 0
            ):
                raise ValueError("ordinals must be unique positive integers")
            selected = tuple(
                item for item in self.candidates if item.ordinal in requested
            )
            missing = requested - {item.ordinal for item in selected}
            if missing:
                raise ValueError(
                    f"requested ordinals are unavailable in staged subjects: {sorted(missing)}"
                )
            return selected
        if self.values.num_samples is not None:
            return self.candidates[: self.values.num_samples]
        return self.candidates

    def _plan(self, candidate: Candidate) -> SequencePlan:
        cached = self._plans.get(candidate.sequence_root)
        if isinstance(cached, CandidateExclusion):
            raise cached
        if cached is None:
            try:
                cached = analyze_sequence(candidate.sequence_root)
            except CandidateExclusion as error:
                self._plans[candidate.sequence_root] = error
                raise
            self._plans[candidate.sequence_root] = cached
        return cached

    def _visibility(self, candidate: Candidate, plan: SequencePlan) -> Visibility:
        cached = self._visibilities.get(candidate.source_id)
        if isinstance(cached, CandidateExclusion):
            raise cached
        if cached is None:
            try:
                cached = camera_visibility(candidate, plan)
            except CandidateExclusion as error:
                self._visibilities[candidate.source_id] = error
                raise
            self._visibilities[candidate.source_id] = cached
        return cached

    def reference_for(
        self,
        candidate: Candidate,
        plan: SequencePlan,
        visibility: Visibility,
    ) -> ReferenceSelection:
        return choose_reference(candidate, plan, visibility, self._visibility)

    @staticmethod
    def _sample_id(candidate: Candidate) -> str:
        return f"{config.TASK_ID}_{config.TASK_NAME}_{candidate.ordinal:09d}"

    @staticmethod
    def _risk_stratum(
        candidate: Candidate,
        plan: SequencePlan,
        reference: ReferenceSelection,
    ) -> str:
        motion = (
            "moderate-lift"
            if plan.max_target_displacement_m < config.MODERATE_LIFT_MAX_METERS
            else "large-lift"
        )
        return (
            f"{config.YCB_VISUAL_DESCRIPTIONS[plan.target_ycb_id]} | "
            f"primary-camera-{candidate.camera_index} | "
            f"reference-camera-{reference.candidate.camera_index} | {motion}"
        )

    def _metadata(
        self,
        candidate: Candidate,
        plan: SequencePlan,
        visibility: Visibility,
        reference: ReferenceSelection,
        prompt: str,
    ) -> dict[str, Any]:
        distractor_names = [
            config.YCB_NAMES[item] for item in visibility.visible_distractor_ids
        ]
        optional = {
            "candidate_ordinal": candidate.ordinal,
            "generation_run_id": self.values.generation_run_id,
            "gate_b_selection_sha256": self.values.selection_sha256,
            "gate_b_run_registration_sha256": (
                self.values.run_registration_sha256
            ),
            "raw_binding": {
                "uri": candidate.raw_uri,
                "version_id": (
                    config.GATE_B_RAW_VERSION_ID
                    if candidate.subject == config.GATE_B_RAW_SUBJECT
                    else None
                ),
                "bytes": (
                    config.GATE_B_RAW_BYTES
                    if candidate.subject == config.GATE_B_RAW_SUBJECT
                    else None
                ),
                "sha256": (
                    config.GATE_B_RAW_SHA256
                    if candidate.subject == config.GATE_B_RAW_SUBJECT
                    else None
                ),
                "source_inventory_sha256": (
                    config.GATE_B_SOURCE_INVENTORY_SHA256
                    if candidate.subject == config.GATE_B_RAW_SUBJECT
                    else None
                ),
            },
            "selection_stratum": self._risk_stratum(candidate, plan, reference),
            "subject": candidate.subject,
            "sequence": candidate.sequence,
            "camera_serial": candidate.camera_serial,
            "language_grounding": {
                "prompt": prompt,
                "target_ycb_id": plan.target_ycb_id,
                "target_object_name": plan.target_name,
                "target_visual_description": visibility.target_visual_description,
                "visible_distractor_ycb_ids": list(visibility.visible_distractor_ids),
                "visible_distractor_names": distractor_names,
                "uses_catalog_name": False,
                "uses_image_position": False,
            },
            "temporal_boundary": {
                "input_frame_ids": list(plan.input_frame_ids),
                "target_frame_ids": list(plan.target_frame_ids),
                "adjacent_without_overlap": True,
                "lift_motion_onset_frame": plan.lift_motion_onset_frame,
            },
            "reference_pairing": {
                "path": config.REFERENCE_PATH,
                "same_subject": True,
                "same_sequence": True,
                "primary_camera_serial": candidate.camera_serial,
                "primary_camera_index": candidate.camera_index,
                "reference_camera_serial": reference.candidate.camera_serial,
                "reference_camera_index": reference.candidate.camera_index,
                "reference_frame_ids": list(plan.input_frame_ids),
                "shared_visible_distractor_ycb_ids": list(
                    reference.shared_distractor_ids
                ),
                "complementarity_score": round(
                    reference.complementarity_score, 9
                ),
                "tie_break": "lowest-official-camera-index",
                "selection_rule_version": "normalized-final-layout-displacement/1",
            },
            "target_motion": {
                "baseline_translation_m": [
                    round(item, 6) for item in plan.baseline_translation_m
                ],
                "onset_displacement_m": round(plan.onset_displacement_m, 6),
                "max_target_displacement_m": round(plan.max_target_displacement_m, 6),
                "official_ycb_grasp_index": plan.grasp_index,
            },
            "camera_visibility": {
                "probe_frames": list(visibility.probe_frames),
                "target_pixels": list(visibility.target_pixels),
                "visible_distractor_min_pixels": list(
                    visibility.visible_distractor_min_pixels
                ),
                "rgb_mean_min": round(visibility.rgb_mean_min, 6),
                "rgb_mean_max": round(visibility.rgb_mean_max, 6),
                "rgb_contrast_min": round(visibility.rgb_contrast_min, 6),
            },
            "reference_visibility": {
                "target_pixels": list(reference.visibility.target_pixels),
                "visible_distractor_min_pixels": list(
                    reference.visibility.visible_distractor_min_pixels
                ),
                "rgb_mean_min": round(reference.visibility.rgb_mean_min, 6),
                "rgb_mean_max": round(reference.visibility.rgb_mean_max, 6),
                "rgb_contrast_min": round(
                    reference.visibility.rgb_contrast_min, 6
                ),
            },
            "answer_leakage_guard": {
                "input_hand_visible": list(visibility.hand_visible),
                "reference_hand_visible": list(reference.visibility.hand_visible),
                "hand_selection_area_gap_pixels": [
                    round(item, 3) if item is not None else None
                    for item in visibility.hand_selection_area_gap_pixels
                ],
                "reference_hand_selection_area_gap_pixels": [
                    round(item, 3) if item is not None else None
                    for item in reference.visibility.hand_selection_area_gap_pixels
                ],
                "minimum_selection_area_gap_pixels": (
                    config.MIN_HAND_SELECTION_AREA_GAP_PIXELS
                ),
                "hand_target_gap_pixels": [
                    round(item, 3) if item is not None else None
                    for item in visibility.hand_target_gap_pixels
                ],
                "minimum_required_gap_pixels": config.MIN_HAND_TARGET_GAP_PIXELS,
                "final_target_gap_pixels": (
                    round(visibility.final_target_gap_pixels, 3)
                    if visibility.final_target_gap_pixels is not None
                    else None
                ),
                "nearest_distractor_gap_pixels": (
                    round(visibility.nearest_distractor_gap_pixels, 3)
                    if visibility.nearest_distractor_gap_pixels is not None
                    else None
                ),
                "maximum_target_proximity_advantage_pixels": (
                    config.MAX_TARGET_PROXIMITY_ADVANTAGE_PIXELS
                ),
                "contact_proxy_frame": visibility.contact_proxy_frame,
                "reference_contact_proxy_frame": (
                    reference.visibility.contact_proxy_frame
                ),
                "input_and_reference_precede_contact": True,
            },
        }
        return {
            "schema_version": "1.0",
            "sample_id": self._sample_id(candidate),
            "task": {
                "id": config.TASK_ID,
                "name": config.TASK_NAME,
                "modality": "rv2v",
            },
            "source": {
                "dataset": config.SOURCE_DATASET,
                "split": dataset_split(candidate),
                "sample_id": candidate.source_id,
                "uri": candidate.raw_uri,
            },
            "media": {
                "input": {
                    "file": "input_video.mp4",
                    "width": config.WIDTH,
                    "height": config.HEIGHT,
                    "fps": config.FPS,
                    "num_frames": config.INPUT_FRAMES,
                },
                "target": {
                    "file": "target_video.mp4",
                    "width": config.WIDTH,
                    "height": config.HEIGHT,
                    "fps": config.FPS,
                    "num_frames": config.TARGET_FRAMES,
                },
            },
            "reference": {"directory": "reference", "assets": []},
            "pipeline": {
                "name": config.TASK_NAME,
                "version": config.PIPELINE_VERSION,
                "commit": self.values.commit,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }

    def generate(self) -> dict[str, Any]:
        generated = 0
        skipped = 0
        exclusions: list[dict[str, Any]] = []
        samples: list[dict[str, Any]] = []
        selected = self._selected()
        for candidate in selected:
            try:
                plan = self._plan(candidate)
                visibility = self._visibility(candidate, plan)
                reference = self.reference_for(candidate, plan, visibility)
                prompt = prompt_for(visibility)
                metadata = self._metadata(
                    candidate, plan, visibility, reference, prompt
                )
                status, validation = publish_sample(
                    self.values.output_root,
                    sample_id=metadata["sample_id"],
                    camera_root=candidate.sequence_root / candidate.camera_serial,
                    reference_camera_root=(
                        reference.candidate.sequence_root
                        / reference.candidate.camera_serial
                    ),
                    input_frame_ids=plan.input_frame_ids,
                    target_frame_ids=plan.target_frame_ids,
                    prompt=prompt,
                    metadata=metadata,
                    commit=self.values.commit,
                )
                generated += int(status == "generated")
                skipped += int(status == "skipped-valid")
                samples.append(
                    {
                        "candidate_ordinal": candidate.ordinal,
                        "sample_id": metadata["sample_id"],
                        "status": status,
                        "sequence": candidate.sequence,
                        "primary_camera_index": candidate.camera_index,
                        "reference_camera_index": reference.candidate.camera_index,
                        "reference_camera_serial": reference.candidate.camera_serial,
                        "reference_complementarity_score": round(
                            reference.complementarity_score, 9
                        ),
                        "shared_visible_distractor_ycb_ids": list(
                            reference.shared_distractor_ids
                        ),
                        "target_ycb_id": plan.target_ycb_id,
                        "target_visual_description": (
                            visibility.target_visual_description
                        ),
                        "prompt": prompt,
                        "selection_stratum": metadata["optional"]["selection_stratum"],
                        "validation": validation,
                    }
                )
            except CandidateExclusion as error:
                exclusions.append(
                    {
                        "candidate_ordinal": candidate.ordinal,
                        "source_id": candidate.source_id,
                        "reason": error.code,
                    }
                )
        return {
            "schema": "task-391-rv2v-generation-result/1",
            "task": config.TASK_ID,
            "pipeline_commit": self.values.commit,
            "available_candidate_count": len(self.candidates),
            "selected_candidate_count": len(selected),
            "generated_count": generated,
            "skipped_valid_count": skipped,
            "excluded_count": len(exclusions),
            "samples": samples,
            "exclusions": exclusions,
        }
