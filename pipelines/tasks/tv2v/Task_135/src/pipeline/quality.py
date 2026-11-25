"""Fail-closed Task 135 quality-disposition engine.

Pixel measurement is deliberately separate from this module. This module consumes complete,
versioned per-frame metrics and sequence dispositions, applies the frozen task thresholds, and
produces deterministic candidate-level decisions without modifying media.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Mapping

from .config import (
    ALIGNMENT_GLOBAL_MAX_PX,
    ALIGNMENT_LOCAL_MEDIAN_MAX_PX,
    ALIGNMENT_LOCAL_P95_MAX_PX,
    ALIGNMENT_MIN_TEXTURED_CELLS,
    ALIGNMENT_REQUIRED_QUADRANTS,
    REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION,
    REGISTRATION_MAX_P95_DIAGONAL_FRACTION,
    REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS,
    REGISTRATION_MIN_CROPPED_VALID_FRACTION,
    REGISTRATION_MIN_HOMOGRAPHY_INLIER_FRACTION,
    REGISTRATION_OUTPUT_CENTRAL_FRACTION,
    REGISTRATION_SIMILARITY_ROTATION_MAX_DEGREES,
    REGISTRATION_SIMILARITY_SCALE_MAX,
    REGISTRATION_SIMILARITY_SCALE_MIN,
    REGISTRATION_TRANSLATION_PHASE_RESPONSE_MIN,
    SDSD_CLIPPED_COMPONENT_MIN_FRACTION,
    SDSD_CLIPPED_RGB_MIN_FRACTION,
    TEMPORAL_CUT_HISTOGRAM_DISTANCE_MIN,
    TEMPORAL_CUT_MATCH_TOLERANCE_FRAMES,
    TEMPORAL_CUT_PIXEL_DIFFERENCE_MIN,
    TEMPORAL_ALLOW_STRICT_SPATIAL_EQUIVALENCE,
    TEMPORAL_MIN_INFORMATIVE_TRANSITIONS,
    TEMPORAL_MIN_TRANSITION_ENERGY,
    TEMPORAL_MAX_CUMULATIVE_CORRECTION_FRAMES,
    TEMPORAL_OFFSET_RADIUS,
    TEMPORAL_OFFSET_SCORE_MARGIN_MIN,
    WINDOW_FRAMES,
)
from .exposure import CandidateExposureEvaluation, normal_exposure_thresholds

FRAME_METRICS_SCHEMA = "task-135-frame-pair-metrics/3"
SEQUENCE_DISPOSITIONS_SCHEMA = "task-135-sequence-dispositions/2"
BASE_QUALITY_REPORT_SCHEMA = "task-135-quality-disposition-report/3"
QUALITY_REPORT_SCHEMA = "task-135-quality-disposition-report/4"

NOT_EVALUATED_MACHINE_EXCLUDED = "not_evaluated_machine_excluded"
PRIVACY_STATUSES = frozenset(
    {
        "clear",
        "retain_private",
        "exclude",
        "unresolved",
        NOT_EVALUATED_MACHINE_EXCLUDED,
    }
)
LENS_STATUSES = frozenset(
    {
        "clear",
        "confirmed",
        "indeterminate",
        "not_applicable",
        NOT_EVALUATED_MACHINE_EXCLUDED,
    }
)
_CANDIDATE_KEY = re.compile(
    r"^(?P<dataset>SDSD|DID)/(?P<stratum>[^/]+)/(?P<split>train|test)/"
    r"(?P<pair>[^/]+)/start-(?P<start>\d{6})$"
)

REASON_ORDER = (
    "decode_failure",
    "geometry_mismatch",
    "input_target_identical",
    "normal_exposure_indeterminate",
    "normal_exposure_gain_insufficient",
    "alignment_global",
    "alignment_local_median",
    "alignment_local_p95",
    "insufficient_textured_cells",
    "insufficient_quadrant_coverage",
    "temporal_alignment_indeterminate",
    "temporal_offset_nonzero",
    "hard_cut",
    "mixed_scene",
    "sdsd_target_overexposure_indeterminate",
    "sdsd_target_overexposure",
    "did_lens_contamination",
    "did_lens_contamination_indeterminate",
    "privacy_excluded",
    "privacy_unresolved",
    "sequence_not_evaluated_machine_excluded",
)
_REASON_RANK = {reason: index for index, reason in enumerate(REASON_ORDER)}


def _required_bool(payload: Mapping[str, object], key: str) -> bool:
    value = payload.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _optional_finite_float(
    payload: Mapping[str, object],
    key: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite number or null")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{key} must be finite")
    if minimum is not None and result < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{key} must be <= {maximum}")
    return result


def _required_nonnegative_int(payload: Mapping[str, object], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a nonnegative integer")
    return value


@dataclass(frozen=True)
class FramePairMetric:
    candidate_key: str
    frame_offset: int
    preprocessing_method: str
    registration_attempted: bool
    output_width: int
    output_height: int
    output_crop_fraction: float
    decode_ok: bool
    geometry_match: bool
    input_target_identical: bool
    global_displacement_px: float | None
    local_median_displacement_px: float | None
    local_p95_displacement_px: float | None
    textured_cell_count: int
    textured_quadrant_count: int
    temporal_offset_frames: int | None
    temporal_alignment_indeterminate: bool
    hard_cut_detected: bool
    mixed_scene_detected: bool
    sdsd_clipped_rgb_fraction: float | None
    sdsd_largest_clipped_component_fraction: float | None

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FramePairMetric":
        if payload.get("schema_version") != FRAME_METRICS_SCHEMA:
            raise ValueError("unsupported frame-pair metric schema")
        candidate_key = payload.get("candidate_key")
        if (
            not isinstance(candidate_key, str)
            or _CANDIDATE_KEY.fullmatch(candidate_key) is None
        ):
            raise ValueError("invalid candidate_key")
        frame_offset = payload.get("frame_offset")
        if (
            isinstance(frame_offset, bool)
            or not isinstance(frame_offset, int)
            or not 0 <= frame_offset < WINDOW_FRAMES
        ):
            raise ValueError(f"frame_offset must be in [0, {WINDOW_FRAMES - 1}]")
        temporal_offset = payload.get("temporal_offset_frames")
        if temporal_offset is not None and (
            isinstance(temporal_offset, bool) or not isinstance(temporal_offset, int)
        ):
            raise ValueError("temporal_offset_frames must be an integer or null")
        textured_quadrants = _required_nonnegative_int(
            payload, "textured_quadrant_count"
        )
        preprocessing_method = payload.get("preprocessing_method")
        if preprocessing_method not in {
            "identity",
            "homography",
            "similarity",
            "translation",
        }:
            raise ValueError(
                "preprocessing_method must be identity, homography, similarity, "
                "or translation"
            )
        registration_attempted = _required_bool(
            payload, "registration_attempted"
        )
        if preprocessing_method in {
            "homography",
            "similarity",
            "translation",
        } and not registration_attempted:
            raise ValueError("registered output requires a registration attempt")
        output_width = _required_nonnegative_int(payload, "output_width")
        output_height = _required_nonnegative_int(payload, "output_height")
        output_crop_fraction = _optional_finite_float(
            payload,
            "output_crop_fraction",
            minimum=min(REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS),
            maximum=max(REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS),
        )
        if output_crop_fraction not in REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS:
            raise ValueError("unsupported output_crop_fraction")
        if output_width < 8 or output_height < 8:
            raise ValueError("output geometry is too small")
        if textured_quadrants > ALIGNMENT_REQUIRED_QUADRANTS:
            raise ValueError(
                f"textured_quadrant_count cannot exceed {ALIGNMENT_REQUIRED_QUADRANTS}"
            )
        return cls(
            candidate_key=candidate_key,
            frame_offset=frame_offset,
            preprocessing_method=str(preprocessing_method),
            registration_attempted=registration_attempted,
            output_width=output_width,
            output_height=output_height,
            output_crop_fraction=output_crop_fraction,
            decode_ok=_required_bool(payload, "decode_ok"),
            geometry_match=_required_bool(payload, "geometry_match"),
            input_target_identical=_required_bool(payload, "input_target_identical"),
            global_displacement_px=_optional_finite_float(
                payload, "global_displacement_px", minimum=0.0
            ),
            local_median_displacement_px=_optional_finite_float(
                payload, "local_median_displacement_px", minimum=0.0
            ),
            local_p95_displacement_px=_optional_finite_float(
                payload, "local_p95_displacement_px", minimum=0.0
            ),
            textured_cell_count=_required_nonnegative_int(
                payload, "textured_cell_count"
            ),
            textured_quadrant_count=textured_quadrants,
            temporal_offset_frames=temporal_offset,
            temporal_alignment_indeterminate=_required_bool(
                payload, "temporal_alignment_indeterminate"
            ),
            hard_cut_detected=_required_bool(payload, "hard_cut_detected"),
            mixed_scene_detected=_required_bool(payload, "mixed_scene_detected"),
            sdsd_clipped_rgb_fraction=_optional_finite_float(
                payload,
                "sdsd_clipped_rgb_fraction",
                minimum=0.0,
                maximum=1.0,
            ),
            sdsd_largest_clipped_component_fraction=_optional_finite_float(
                payload,
                "sdsd_largest_clipped_component_fraction",
                minimum=0.0,
                maximum=1.0,
            ),
        )


@dataclass(frozen=True)
class SequenceDisposition:
    stable_key: str
    lens_contamination: str
    privacy: str
    rationale: str

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "SequenceDisposition":
        stable_key = payload.get("stable_key")
        if not isinstance(stable_key, str) or stable_key.count("/") != 3:
            raise ValueError("invalid sequence stable_key")
        lens = payload.get("lens_contamination")
        if lens not in LENS_STATUSES:
            raise ValueError(f"{stable_key}: invalid lens_contamination")
        privacy = payload.get("privacy")
        if privacy not in PRIVACY_STATUSES:
            raise ValueError(f"{stable_key}: invalid privacy status")
        rationale = payload.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError(f"{stable_key}: rationale must be non-empty")
        dataset = stable_key.split("/", 1)[0]
        if dataset == "DID" and lens == "not_applicable":
            raise ValueError(f"{stable_key}: DID lens status cannot be not_applicable")
        if dataset == "SDSD" and lens != "not_applicable":
            raise ValueError(f"{stable_key}: SDSD lens status must be not_applicable")
        return cls(
            stable_key=stable_key,
            lens_contamination=str(lens),
            privacy=str(privacy),
            rationale=rationale.strip(),
        )


@dataclass(frozen=True)
class CandidateDisposition:
    stable_key: str
    status: str
    requires_private_evidence: bool
    exclusion_reasons: tuple[str, ...]
    reason_frame_offsets: Mapping[str, tuple[int, ...]]
    temporal_alignment_disposition: str
    output_crop_fraction: float
    similarity_frame_offsets: tuple[int, ...]
    translation_frame_offsets: tuple[int, ...]
    normal_exposure: CandidateExposureEvaluation | None

    def to_dict(
        self, *, include_normal_exposure: bool = True
    ) -> dict[str, object]:
        result: dict[str, object] = {
            "stable_key": self.stable_key,
            "status": self.status,
            "requires_private_evidence": self.requires_private_evidence,
            "exclusion_reasons": list(self.exclusion_reasons),
            "reason_frame_offsets": {
                reason: list(self.reason_frame_offsets[reason])
                for reason in self.exclusion_reasons
                if reason in self.reason_frame_offsets
            },
            "temporal_alignment_disposition": self.temporal_alignment_disposition,
            "output_crop_fraction": self.output_crop_fraction,
            "similarity_frame_offsets": list(self.similarity_frame_offsets),
            "translation_frame_offsets": list(self.translation_frame_offsets),
        }
        if include_normal_exposure:
            result["normal_exposure"] = (
                self.normal_exposure.summary_dict()
                if self.normal_exposure is not None
                else {"status": "not_measured_preexisting_machine_exclusion"}
            )
        return result


@dataclass(frozen=True)
class CandidateMachineEvaluation:
    """Candidate-level machine result before lens and privacy dispositions."""

    stable_key: str
    exclusion_reasons: tuple[str, ...]
    reason_frame_offsets: Mapping[str, tuple[int, ...]]
    temporal_alignment_disposition: str
    output_crop_fraction: float
    similarity_frame_offsets: tuple[int, ...]
    translation_frame_offsets: tuple[int, ...]


def sequence_key_for_candidate(candidate_key: str) -> str:
    match = _CANDIDATE_KEY.fullmatch(candidate_key)
    if match is None:
        raise ValueError(f"invalid candidate stable key: {candidate_key}")
    return candidate_key.rsplit("/start-", 1)[0]


def frame_exclusion_reasons(metric: FramePairMetric, dataset: str) -> tuple[str, ...]:
    reasons: list[str] = []
    if not metric.decode_ok:
        reasons.append("decode_failure")
    if not metric.geometry_match:
        reasons.append("geometry_mismatch")
    if metric.input_target_identical:
        reasons.append("input_target_identical")
    if (
        metric.global_displacement_px is None
        or metric.global_displacement_px > ALIGNMENT_GLOBAL_MAX_PX
    ):
        reasons.append("alignment_global")
    if (
        metric.local_median_displacement_px is None
        or metric.local_median_displacement_px > ALIGNMENT_LOCAL_MEDIAN_MAX_PX
    ):
        reasons.append("alignment_local_median")
    if (
        metric.local_p95_displacement_px is None
        or metric.local_p95_displacement_px > ALIGNMENT_LOCAL_P95_MAX_PX
    ):
        reasons.append("alignment_local_p95")
    if metric.textured_cell_count < ALIGNMENT_MIN_TEXTURED_CELLS:
        reasons.append("insufficient_textured_cells")
    if metric.textured_quadrant_count < ALIGNMENT_REQUIRED_QUADRANTS:
        reasons.append("insufficient_quadrant_coverage")
    if metric.temporal_alignment_indeterminate:
        reasons.append("temporal_alignment_indeterminate")
    elif metric.temporal_offset_frames is None:
        reasons.append("temporal_alignment_indeterminate")
    elif metric.temporal_offset_frames != 0:
        reasons.append("temporal_offset_nonzero")
    if metric.hard_cut_detected:
        reasons.append("hard_cut")
    if metric.mixed_scene_detected:
        reasons.append("mixed_scene")
    if dataset == "SDSD":
        clipped = metric.sdsd_clipped_rgb_fraction
        component = metric.sdsd_largest_clipped_component_fraction
        if clipped is None or component is None:
            reasons.append("sdsd_target_overexposure_indeterminate")
        elif (
            clipped >= SDSD_CLIPPED_RGB_MIN_FRACTION
            and component >= SDSD_CLIPPED_COMPONENT_MIN_FRACTION
        ):
            reasons.append("sdsd_target_overexposure")
    elif (
        metric.sdsd_clipped_rgb_fraction is not None
        or metric.sdsd_largest_clipped_component_fraction is not None
    ):
        raise ValueError(
            f"{metric.candidate_key}: DID frame carries SDSD exposure metrics"
        )
    return tuple(reasons)


def evaluate_candidate_machine(
    stable_key: str,
    dataset: str,
    metrics: Iterable[FramePairMetric],
    normal_exposure: CandidateExposureEvaluation | None = None,
    *,
    require_normal_exposure: bool = False,
) -> CandidateMachineEvaluation:
    """Apply machine rules, including the bounded temporal-equivalence exception.

    Temporal ambiguity is waived only when it is the candidate's sole machine reason.
    Therefore every ordinal frame pair must still pass every frozen decode, geometry,
    spatial-alignment, scene-boundary, and exposure rule.
    """

    if not isinstance(stable_key, str) or not isinstance(dataset, str):
        raise ValueError("candidate is missing stable_key or dataset")
    if dataset not in {"SDSD", "DID"}:
        raise ValueError(f"{stable_key}: unsupported dataset")
    ordered = sorted(metrics, key=lambda item: item.frame_offset)
    offsets = [item.frame_offset for item in ordered]
    if offsets != list(range(WINDOW_FRAMES)):
        raise ValueError(
            f"{stable_key}: requires exactly one metric for every frame offset"
        )
    if any(item.candidate_key != stable_key for item in ordered):
        raise ValueError(f"{stable_key}: frame metric identity mismatch")
    output_crop_fractions = {item.output_crop_fraction for item in ordered}
    if len(output_crop_fractions) != 1:
        raise ValueError(
            f"{stable_key}: output crop fraction changes within the candidate"
        )
    output_crop_fraction = next(iter(output_crop_fractions))
    similarity_frame_offsets = tuple(
        item.frame_offset
        for item in ordered
        if item.preprocessing_method == "similarity"
    )
    translation_frame_offsets = tuple(
        item.frame_offset
        for item in ordered
        if item.preprocessing_method == "translation"
    )
    reason_offsets: dict[str, list[int]] = {}
    for metric in ordered:
        for reason in frame_exclusion_reasons(metric, dataset):
            reason_offsets.setdefault(reason, []).append(metric.frame_offset)

    observed_reasons = set(reason_offsets)
    if observed_reasons == {"temporal_alignment_indeterminate"}:
        if not TEMPORAL_ALLOW_STRICT_SPATIAL_EQUIVALENCE:
            temporal_disposition = "indeterminate_unresolved"
        else:
            reason_offsets.pop("temporal_alignment_indeterminate")
            temporal_disposition = "strict_spatial_equivalence"
    elif "temporal_offset_nonzero" in observed_reasons:
        temporal_disposition = "nonzero_offset"
    elif "temporal_alignment_indeterminate" in observed_reasons:
        temporal_disposition = "indeterminate_unresolved"
    else:
        temporal_disposition = "unique_zero_offset"

    if not reason_offsets and require_normal_exposure:
        if normal_exposure is None:
            reason_offsets["normal_exposure_indeterminate"] = []
        elif normal_exposure.stable_key != stable_key:
            raise ValueError(f"{stable_key}: normal-exposure identity mismatch")
        elif not normal_exposure.passes:
            reason_offsets["normal_exposure_gain_insufficient"] = list(
                normal_exposure.failing_frame_offsets
            )

    reasons = tuple(
        sorted(reason_offsets, key=lambda reason: _REASON_RANK[reason])
    )
    return CandidateMachineEvaluation(
        stable_key=stable_key,
        exclusion_reasons=reasons,
        reason_frame_offsets={
            reason: tuple(reason_offsets[reason]) for reason in reason_offsets
        },
        temporal_alignment_disposition=temporal_disposition,
        output_crop_fraction=output_crop_fraction,
        similarity_frame_offsets=similarity_frame_offsets,
        translation_frame_offsets=translation_frame_offsets,
    )


def evaluate_candidate(
    candidate: Mapping[str, object],
    metrics: Iterable[FramePairMetric],
    sequence: SequenceDisposition,
    normal_exposure: CandidateExposureEvaluation | None = None,
    *,
    require_normal_exposure: bool = False,
) -> CandidateDisposition:
    stable_key = candidate.get("stable_key")
    dataset = candidate.get("dataset")
    if not isinstance(stable_key, str) or not isinstance(dataset, str):
        raise ValueError("candidate is missing stable_key or dataset")
    if dataset not in {"SDSD", "DID"}:
        raise ValueError(f"{stable_key}: unsupported dataset")
    if sequence.stable_key != sequence_key_for_candidate(stable_key):
        raise ValueError(f"{stable_key}: sequence disposition identity mismatch")
    machine = evaluate_candidate_machine(
        stable_key,
        dataset,
        metrics,
        normal_exposure,
        require_normal_exposure=require_normal_exposure,
    )
    sequence_reasons: list[str] = []
    if dataset == "DID":
        if sequence.lens_contamination == "confirmed":
            sequence_reasons.append("did_lens_contamination")
        elif sequence.lens_contamination == "indeterminate":
            sequence_reasons.append("did_lens_contamination_indeterminate")
    if sequence.privacy == "exclude":
        sequence_reasons.append("privacy_excluded")
    elif sequence.privacy == "unresolved":
        sequence_reasons.append("privacy_unresolved")
    if (
        sequence.privacy == NOT_EVALUATED_MACHINE_EXCLUDED
        or sequence.lens_contamination == NOT_EVALUATED_MACHINE_EXCLUDED
    ):
        sequence_reasons.append("sequence_not_evaluated_machine_excluded")
    reasons = sorted(
        set(machine.exclusion_reasons) | set(sequence_reasons),
        key=lambda reason: _REASON_RANK[reason],
    )
    return CandidateDisposition(
        stable_key=stable_key,
        status="eligible" if not reasons else "excluded",
        requires_private_evidence=sequence.privacy == "retain_private",
        exclusion_reasons=tuple(reasons),
        reason_frame_offsets={
            reason: machine.reason_frame_offsets[reason]
            for reason in machine.reason_frame_offsets
        },
        temporal_alignment_disposition=machine.temporal_alignment_disposition,
        output_crop_fraction=machine.output_crop_fraction,
        similarity_frame_offsets=machine.similarity_frame_offsets,
        translation_frame_offsets=machine.translation_frame_offsets,
        normal_exposure=normal_exposure,
    )


def frozen_thresholds() -> dict[str, object]:
    return {
        "alignment_global_max_px": ALIGNMENT_GLOBAL_MAX_PX,
        "alignment_local_median_max_px": ALIGNMENT_LOCAL_MEDIAN_MAX_PX,
        "alignment_local_p95_max_px": ALIGNMENT_LOCAL_P95_MAX_PX,
        "alignment_min_textured_cells": ALIGNMENT_MIN_TEXTURED_CELLS,
        "alignment_required_quadrants": ALIGNMENT_REQUIRED_QUADRANTS,
        "registration_output_central_fraction": (
            REGISTRATION_OUTPUT_CENTRAL_FRACTION
        ),
        "registration_allowed_output_central_fractions": list(
            REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS
        ),
        "registration_min_homography_inlier_fraction": (
            REGISTRATION_MIN_HOMOGRAPHY_INLIER_FRACTION
        ),
        "registration_min_cropped_valid_fraction": (
            REGISTRATION_MIN_CROPPED_VALID_FRACTION
        ),
        "registration_max_p95_diagonal_fraction": (
            REGISTRATION_MAX_P95_DIAGONAL_FRACTION
        ),
        "registration_max_displacement_diagonal_fraction": (
            REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION
        ),
        "registration_similarity_scale_min": REGISTRATION_SIMILARITY_SCALE_MIN,
        "registration_similarity_scale_max": REGISTRATION_SIMILARITY_SCALE_MAX,
        "registration_similarity_rotation_max_degrees": (
            REGISTRATION_SIMILARITY_ROTATION_MAX_DEGREES
        ),
        "registration_translation_phase_response_min": (
            REGISTRATION_TRANSLATION_PHASE_RESPONSE_MIN
        ),
        "sdsd_clipped_rgb_min_fraction": SDSD_CLIPPED_RGB_MIN_FRACTION,
        "sdsd_clipped_component_min_fraction": (SDSD_CLIPPED_COMPONENT_MIN_FRACTION),
        "temporal_offset_radius_frames": TEMPORAL_OFFSET_RADIUS,
        "temporal_allow_strict_spatial_equivalence": (
            TEMPORAL_ALLOW_STRICT_SPATIAL_EQUIVALENCE
        ),
        "temporal_max_cumulative_correction_frames": (
            TEMPORAL_MAX_CUMULATIVE_CORRECTION_FRAMES
        ),
        "temporal_min_transition_energy": TEMPORAL_MIN_TRANSITION_ENERGY,
        "temporal_min_informative_transitions": (TEMPORAL_MIN_INFORMATIVE_TRANSITIONS),
        "temporal_offset_score_margin_min": TEMPORAL_OFFSET_SCORE_MARGIN_MIN,
        "temporal_cut_pixel_difference_min": (TEMPORAL_CUT_PIXEL_DIFFERENCE_MIN),
        "temporal_cut_histogram_distance_min": (TEMPORAL_CUT_HISTOGRAM_DISTANCE_MIN),
        "temporal_cut_match_tolerance_frames": (TEMPORAL_CUT_MATCH_TOLERANCE_FRAMES),
        "normal_exposure": normal_exposure_thresholds(),
    }
