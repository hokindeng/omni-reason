"""Resumable, fail-closed RVM renderability audit for Task 108."""

from __future__ import annotations

import json
import math
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import config as defaults
from .corridor import (
    CORRIDOR_CONSTRAINT_METHOD,
    DEPTH_LINE_FAMILY_BIN_WIDTH_DEGREES,
    MAXIMUM_BASE_DEPTH_DISPLACEMENT_BBOX_HEIGHTS,
    MAXIMUM_BASE_TO_RAW_DEPTH_RATIO,
    MAXIMUM_DEPTH_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS,
    MAXIMUM_DEPTH_HEADING_MAXIMUM_RESIDUAL_DEGREES,
    MAXIMUM_DEPTH_HEADING_MEDIAN_RESIDUAL_DEGREES,
    MAXIMUM_DEPTH_HEADING_RANGE_DEGREES,
    MAXIMUM_DEPTH_LINE_FAMILY_DISTANCE_BBOX_HEIGHTS,
    MAXIMUM_DEPTH_LINE_FAMILY_SEED_ERROR_DEGREES,
    MAXIMUM_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS,
    MAXIMUM_RAW_HEADING_RANGE_DEGREES,
    MAXIMUM_RAW_HEADING_RESIDUAL_DEGREES,
    MINIMUM_FOOT_PATH_PRIMARY_VARIANCE_FRACTION,
    MINIMUM_DEPTH_COLLAPSE_TARGET_FRACTION,
    MINIMUM_DEPTH_FOOT_PATH_PRIMARY_VARIANCE_FRACTION,
    MINIMUM_RAW_DEPTH_DISPLACEMENT_BBOX_HEIGHTS,
    MINIMUM_SUSTAINED_CORRIDOR_CONFLICT_DEGREES,
    MINIMUM_SUSPICIOUS_BASE_HEADING_RANGE_DEGREES,
    MINIMUM_SUSPICIOUS_BASE_HEADING_RESIDUAL_DEGREES,
)
from .generate import (
    CAMERA_BASELINE_MASK_POLICY,
    CAMERA_BASELINE_METHOD,
    CAMERA_REFINEMENT_METHOD,
    CAMERA_REGISTRATION_METHOD,
    CAMERA_MOVING_MASK_POLICY,
    HUMAN_MATTING_METHOD,
    MAXIMUM_FOREGROUND_FRACTION,
    MINIMUM_FOREGROUND_FRACTION,
    MINIMUM_FOREGROUND_HEIGHT_FRACTION,
    MINIMUM_RELATIVE_FOREGROUND_FRACTION,
    MINIMUM_RELATIVE_FOREGROUND_HEIGHT,
    RVM_MODEL_SHA256,
    _homography_local_metrics,
    camera_compensated_future_transforms,
    draw_input_frame,
    draw_target_frame,
    file_sha256,
    frame_path,
    human_video_mattes,
    load_pedestrian_boxes,
    load_track_annotations,
    resolve_frame_dir,
    resolve_gt_path,
    transform_box,
    transform_point,
    validate_future_person_mattes,
    validate_inputs,
    validate_target_frame,
)
from .population import build_population_configs


RENDERABILITY_AUDIT_SCHEMA = "task108-renderability-audit/1"
RENDERABILITY_SCOPE = "all 31 unencoded target frames per candidate"

_CANDIDATE_FAILURE_PATTERNS = (
    (
        "Could not isolate the selected pedestrian foreground",
        "no_selected_foreground",
    ),
    (
        "foreground occupies an implausible bbox fraction",
        "foreground_fraction",
    ),
    (
        "foreground does not span enough of the future body",
        "foreground_height",
    ),
    (
        "foreground is vertically misaligned with the future bbox",
        "foreground_vertical_alignment",
    ),
    (
        "foreground changes implausibly across the clip",
        "foreground_temporal_instability",
    ),
    (
        "Camera registration",
        "camera_registration",
    ),
    (
        "Corridor constraint",
        "corridor_constraint",
    ),
    (
        "Future pedestrian bbox does not intersect the frame",
        "future_bbox_outside_frame",
    ),
    (
        "true future pedestrian would be clipped by the output frame",
        "future_foreground_clipped",
    ),
    (
        "camera-compensated future pedestrian would be clipped by the output frame",
        "camera_compensated_foreground_clipped",
    ),
    (
        "Future annotation box does not contain the complete future foreground",
        "future_foreground_outside_annotation",
    ),
    (
        "Camera-compensated future annotation box does not contain the complete "
        "future foreground",
        "camera_compensated_foreground_outside_annotation",
    ),
    (
        "Transferred pedestrian dimensions changed",
        "future_geometry_changed",
    ),
    (
        "Future pedestrian foot anchor does not match",
        "future_foot_anchor_changed",
    ),
    (
        "Camera-compensated future pedestrian foot anchor changed",
        "camera_compensated_foot_anchor_changed",
    ),
    (
        "target frame unexpectedly equals its marked input frame",
        "missing_target_edit",
    ),
    (
        "target changed pixels outside declared edit regions",
        "edit_outside_declared_region",
    ),
)
_CANDIDATE_FAILURE_REASONS = frozenset(
    reason for _, reason in _CANDIDATE_FAILURE_PATTERNS
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_candidate_failure(exc: Exception) -> str | None:
    """Return a stable candidate-level reason, or None for an audit/infrastructure error."""
    message = str(exc)
    for pattern, reason in _CANDIDATE_FAILURE_PATTERNS:
        if pattern in message:
            return reason
    return None


def validate_human_matting_evidence(matting: dict) -> None:
    """Validate the complete-clip foreground summary and every current QA gate."""
    if matting.get("frames_checked") != defaults.TARGET_FRAME_COUNT:
        raise ValueError("Human-matting frame evidence changed")
    fields = (
        "minimum_fraction",
        "maximum_fraction",
        "median_fraction",
        "minimum_height_fraction",
        "maximum_height_fraction",
        "median_height_fraction",
    )
    try:
        metrics = {field: float(matting[field]) for field in fields}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Human-matting summary evidence is invalid") from exc
    if any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0
        for value in metrics.values()
    ):
        raise ValueError("Human-matting summary evidence is invalid")
    if not (
        metrics["minimum_fraction"]
        <= metrics["median_fraction"]
        <= metrics["maximum_fraction"]
        and metrics["minimum_height_fraction"]
        <= metrics["median_height_fraction"]
        <= metrics["maximum_height_fraction"]
    ):
        raise ValueError("Human-matting summary order changed")
    if (
        metrics["minimum_fraction"] < MINIMUM_FOREGROUND_FRACTION
        or metrics["maximum_fraction"] > MAXIMUM_FOREGROUND_FRACTION
        or metrics["minimum_height_fraction"]
        < MINIMUM_FOREGROUND_HEIGHT_FRACTION
        or metrics["minimum_fraction"]
        < metrics["median_fraction"] * MINIMUM_RELATIVE_FOREGROUND_FRACTION
        or metrics["minimum_height_fraction"]
        < metrics["median_height_fraction"] * MINIMUM_RELATIVE_FOREGROUND_HEIGHT
    ):
        raise ValueError("Human-matting summary QA gate failed")


def _axis_angle_difference_degrees(first: float, second: float) -> float:
    difference = abs(first - second) % 180.0
    return min(difference, 180.0 - difference)


def _validate_nearest_depth_line_family_evidence(corridor: dict) -> None:
    """Recompute the depth-only nearest finite-line family from sealed candidates."""
    import numpy as np

    targets = corridor.get("targets", [])
    if len(targets) != defaults.TARGET_FRAME_COUNT:
        raise ValueError("Camera-registration depth line targets changed")
    candidates_by_frame = []
    seed_bins = set()
    detected_frames = 0
    for target_index, target in enumerate(targets, start=1):
        try:
            current_foot = tuple(float(value) for value in target["current_foot"])
            box_height = float(target["current_bbox_height"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Camera-registration depth line target geometry changed"
            ) from exc
        if (
            target.get("target_index") != target_index
            or len(current_foot) != 2
            or not np.isfinite(current_foot).all()
            or not math.isfinite(box_height)
            or box_height <= 0.0
        ):
            raise ValueError(
                "Camera-registration depth line target geometry changed"
            )
        candidates = target.get("line_candidates")
        if not isinstance(candidates, list):
            raise ValueError("Camera-registration depth line candidates changed")
        validated = []
        for candidate in candidates:
            try:
                x1 = float(candidate["x1"])
                y1 = float(candidate["y1"])
                x2 = float(candidate["x2"])
                y2 = float(candidate["y2"])
                angle = float(candidate["angle_degrees"])
                length = float(candidate["length"])
                segment_distance = float(candidate["segment_distance"])
                midpoint_distance = float(candidate["midpoint_distance"])
                weight = float(candidate["weight"])
                normalized_distance = float(
                    candidate[
                        "normalized_segment_distance_bbox_heights"
                    ]
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Camera-registration depth line candidate changed"
                ) from exc
            values = (
                x1,
                y1,
                x2,
                y2,
                angle,
                length,
                segment_distance,
                midpoint_distance,
                weight,
                normalized_distance,
            )
            if (
                not np.isfinite(values).all()
                or not 0.0 <= angle < 180.0
                or min(
                    length,
                    segment_distance,
                    midpoint_distance,
                    weight,
                    normalized_distance,
                )
                < 0.0
            ):
                raise ValueError(
                    "Camera-registration depth line candidate is invalid"
                )
            dx = x2 - x1
            dy = y2 - y1
            expected_length = math.hypot(dx, dy)
            if expected_length <= 0.0:
                raise ValueError(
                    "Camera-registration depth line candidate geometry changed"
                )
            horizontal_fraction = abs(dx) / expected_length
            vertical_fraction = abs(dy) / expected_length
            midpoint = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
            projection = max(
                0.0,
                min(
                    1.0,
                    (
                        (current_foot[0] - x1) * dx
                        + (current_foot[1] - y1) * dy
                    )
                    / (expected_length * expected_length),
                ),
            )
            closest = (x1 + projection * dx, y1 + projection * dy)
            expected_segment_distance = math.dist(current_foot, closest)
            expected_midpoint_distance = math.dist(current_foot, midpoint)
            expected_angle = math.degrees(math.atan2(dy, dx)) % 180.0
            expected_normalized_distance = (
                expected_segment_distance / box_height
            )
            maximum_midpoint_distance = max(100.0, box_height * 6.0)
            expected_weight = (
                expected_length
                / (1.0 + expected_segment_distance / max(1.0, box_height))
                / (1.0 + expected_midpoint_distance / maximum_midpoint_distance)
            )
            expected_values = (
                (length, expected_length),
                (segment_distance, expected_segment_distance),
                (midpoint_distance, expected_midpoint_distance),
                (angle, expected_angle),
                (normalized_distance, expected_normalized_distance),
                (weight, expected_weight),
            )
            if (
                expected_length < max(12.0, box_height * 0.8)
                or horizontal_fraction < 0.18
                or vertical_fraction < 0.22
                or expected_segment_distance > max(45.0, box_height * 3.5)
                or expected_midpoint_distance > maximum_midpoint_distance
                or any(
                    not math.isclose(
                        observed,
                        expected,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                    for observed, expected in expected_values
                )
            ):
                raise ValueError(
                    "Camera-registration depth line candidate geometry changed"
                )
            validated.append(candidate)
            seed_bins.add(
                int(angle // DEPTH_LINE_FAMILY_BIN_WIDTH_DEGREES)
            )
        if validated:
            detected_frames += 1
        candidates_by_frame.append(validated)

    fitted_families = []
    minimum_coherent = math.ceil(defaults.TARGET_FRAME_COUNT * (2.0 / 3.0))
    for seed_bin in sorted(seed_bins):
        seed_angle = (
            seed_bin + 0.5
        ) * DEPTH_LINE_FAMILY_BIN_WIDTH_DEGREES
        selected = []
        for index, candidates in enumerate(candidates_by_frame):
            matching = [
                candidate
                for candidate in candidates
                if _axis_angle_difference_degrees(
                    float(candidate["angle_degrees"]), seed_angle
                )
                <= MAXIMUM_DEPTH_LINE_FAMILY_SEED_ERROR_DEGREES
            ]
            if not matching:
                continue
            candidate = min(
                matching,
                key=lambda item: (
                    float(
                        item[
                            "normalized_segment_distance_bbox_heights"
                        ]
                    ),
                    -float(item["weight"]),
                    float(item["angle_degrees"]),
                ),
            )
            selected.append((index, candidate))
        if len(selected) < minimum_coherent:
            continue
        indices = np.asarray(
            [index for index, _ in selected], dtype=np.float64
        )
        angles = np.asarray(
            [
                seed_angle
                + (
                    (
                        float(candidate["angle_degrees"])
                        - seed_angle
                        + 90.0
                    )
                    % 180.0
                    - 90.0
                )
                for _, candidate in selected
            ],
            dtype=np.float64,
        )
        weights = np.asarray(
            [
                1.0
                / (
                    0.25
                    + float(
                        candidate[
                            "normalized_segment_distance_bbox_heights"
                        ]
                    )
                )
                for _, candidate in selected
            ],
            dtype=np.float64,
        )
        coefficients = np.polyfit(indices, angles, 1, w=weights)
        residuals = np.abs(angles - np.polyval(coefficients, indices))
        median_error = float(np.median(residuals))
        maximum_error = float(np.max(residuals))
        if median_error > 5.0 or maximum_error > 15.0:
            continue
        distances = np.asarray(
            [
                float(
                    candidate[
                        "normalized_segment_distance_bbox_heights"
                    ]
                )
                for _, candidate in selected
            ],
            dtype=np.float64,
        )
        maximum_distance = float(np.max(distances))
        if maximum_distance > MAXIMUM_DEPTH_LINE_FAMILY_DISTANCE_BBOX_HEIGHTS:
            continue
        fitted_families.append(
            {
                "seed_angle_degrees": seed_angle,
                "coefficients": coefficients,
                "selected": selected,
                "coherent_corridor_frames": len(selected),
                "median_segment_distance_bbox_heights": float(
                    np.median(distances)
                ),
                "maximum_segment_distance_bbox_heights": maximum_distance,
                "fit_median_error_degrees": median_error,
                "fit_maximum_error_degrees": maximum_error,
            }
        )
    if not fitted_families:
        raise ValueError("Camera-registration depth line family changed")
    chosen = min(
        fitted_families,
        key=lambda item: (
            float(item["median_segment_distance_bbox_heights"]),
            float(item["maximum_segment_distance_bbox_heights"]),
            float(item["fit_median_error_degrees"]),
            -int(item["coherent_corridor_frames"]),
            float(item["seed_angle_degrees"]),
        ),
    )
    expected_summary = {
        "detected_target_frames": detected_frames,
        "minimum_detected_target_frames": math.ceil(
            defaults.TARGET_FRAME_COUNT * 0.80
        ),
        "coherent_corridor_frames": chosen["coherent_corridor_frames"],
        "minimum_coherent_corridor_frames": minimum_coherent,
        "evaluated_family_count": len(fitted_families),
    }
    if any(
        int(corridor.get(key, -1)) != value
        for key, value in expected_summary.items()
    ):
        raise ValueError("Camera-registration depth line family counts changed")
    expected_floats = {
        "fit_slope_degrees_per_frame": float(chosen["coefficients"][0]),
        "fit_intercept_degrees": float(chosen["coefficients"][1]),
        "fit_median_error_degrees": chosen["fit_median_error_degrees"],
        "fit_maximum_error_degrees": chosen["fit_maximum_error_degrees"],
        "selected_seed_angle_degrees": chosen["seed_angle_degrees"],
        "median_segment_distance_bbox_heights": chosen[
            "median_segment_distance_bbox_heights"
        ],
        "maximum_segment_distance_bbox_heights": chosen[
            "maximum_segment_distance_bbox_heights"
        ],
    }
    if any(
        not math.isclose(
            float(corridor.get(key, math.nan)),
            value,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
        for key, value in expected_floats.items()
    ):
        raise ValueError("Camera-registration depth line family fit changed")
    if corridor.get("family_selection_mode") != "nearest_finite_segment_family":
        raise ValueError("Camera-registration depth line selection changed")

    selected_by_frame = {
        index: candidate for index, candidate in chosen["selected"]
    }
    for index, (target, candidates) in enumerate(
        zip(targets, candidates_by_frame)
    ):
        selected = selected_by_frame.get(index)
        observed_angle = target.get("detected_angle_degrees")
        observed_px = target.get("selected_family_segment_distance_px")
        observed_normalized = target.get(
            "selected_family_segment_distance_bbox_heights"
        )
        family = (
            [
                candidate
                for candidate in candidates
                if _axis_angle_difference_degrees(
                    float(candidate["angle_degrees"]),
                    float(chosen["seed_angle_degrees"]),
                )
                <= MAXIMUM_DEPTH_LINE_FAMILY_SEED_ERROR_DEGREES
            ]
            if selected is not None
            else []
        )
        total_weight = float(
            sum(float(item["weight"]) for item in candidates)
        )
        family_weight = float(sum(float(item["weight"]) for item in family))
        expected_fraction = (
            family_weight / total_weight if total_weight > 0.0 else 0.0
        )
        if (
            int(target.get("candidate_count", -1)) != len(candidates)
            or int(target.get("family_count", -1)) != len(family)
            or not math.isclose(
                float(target.get("family_weight_fraction", math.nan)),
                expected_fraction,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        ):
            raise ValueError(
                "Camera-registration depth line target family changed"
            )
        if selected is None:
            if any(
                value is not None
                for value in (observed_angle, observed_px, observed_normalized)
            ):
                raise ValueError(
                    "Camera-registration depth line missing-frame evidence changed"
                )
            continue
        if (
            not math.isclose(
                float(observed_angle),
                float(selected["angle_degrees"]),
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or not math.isclose(
                float(observed_px),
                float(selected["segment_distance"]),
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or not math.isclose(
                float(observed_normalized),
                float(
                    selected[
                        "normalized_segment_distance_bbox_heights"
                    ]
                ),
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        ):
            raise ValueError(
                "Camera-registration depth line target selection changed"
            )


def validate_camera_registration_evidence(registration: dict) -> None:
    """Validate adjacent homographies, exact composition, and trajectory evidence."""
    import cv2
    import numpy as np

    if registration.get("method") != CAMERA_REGISTRATION_METHOD:
        raise ValueError("Camera-registration evidence method changed")
    if registration.get("moving_mask_policy") != CAMERA_MOVING_MASK_POLICY:
        raise ValueError("Camera-registration moving-mask policy changed")
    if (
        registration.get("corridor_constraint_method")
        != CORRIDOR_CONSTRAINT_METHOD
    ):
        raise ValueError("Camera-registration corridor method changed")
    adjacent = list(registration.get("adjacent_metrics", []))
    horizon = list(registration.get("horizon_metrics", []))
    trajectories = list(registration.get("trajectories", []))
    corridor = registration.get("corridor_constraint", {})
    corridor_targets = list(corridor.get("targets", []))
    corridor_applied = corridor.get("applied")
    constraint_mode = corridor.get("constraint_mode")
    if corridor.get("method") != CORRIDOR_CONSTRAINT_METHOD:
        raise ValueError("Camera-registration corridor evidence method changed")
    if corridor_applied is True:
        local_line_applied = bool(
            constraint_mode == "local_line"
            and corridor.get("decision") == "apply_corridor"
            and corridor.get("reason")
            == "straight_subject_with_suspicious_base_and_stable_corridor"
            and corridor.get("line_evidence_evaluated") is True
        )
        depth_progress_applied = bool(
            constraint_mode == "depth_progress"
            and corridor.get("decision") == "apply_depth_progress"
            and corridor.get("reason")
            == "camera_compensation_collapsed_consistent_raw_depth_progress"
            and corridor.get("line_evidence_evaluated") is True
        )
        if (
            not (local_line_applied or depth_progress_applied)
            or len(corridor_targets) != defaults.TARGET_FRAME_COUNT
        ):
            raise ValueError("Camera-registration applied corridor evidence changed")
    elif corridor_applied is False:
        if (
            corridor.get("decision") != "preserve_base"
            or constraint_mode != "none"
            or corridor.get("line_evidence_evaluated") is not False
            or corridor.get("reason")
            not in {
                "subject_trajectory_not_approximately_straight",
                "base_trajectory_not_suspicious",
            }
            or corridor_targets
        ):
            raise ValueError("Camera-registration preserved-base evidence changed")
    else:
        raise ValueError("Camera-registration corridor decision changed")
    if len(adjacent) != defaults.INPUT_FRAME_COUNT - 1:
        raise ValueError("Camera-registration adjacent-pair evidence changed")
    if len(horizon) != defaults.TARGET_FRAME_COUNT:
        raise ValueError("Camera-registration composed-horizon evidence changed")
    if len(trajectories) != defaults.TARGET_FRAME_COUNT:
        raise ValueError("Camera-registration trajectory evidence changed")
    if (
        registration.get("adjacent_pairs_checked")
        != defaults.INPUT_FRAME_COUNT - 1
        or registration.get("composed_horizons_checked")
        != defaults.TARGET_FRAME_COUNT
        or registration.get("transforms_per_horizon")
        != defaults.FUTURE_HORIZON_RAW_FRAMES
    ):
        raise ValueError("Camera-registration evidence counts changed")
    if corridor_applied and constraint_mode in {
        "local_line",
        "depth_progress",
    } and (
        int(corridor.get("detected_target_frames", 0))
        < int(corridor.get("minimum_detected_target_frames", 1))
        or int(corridor.get("coherent_corridor_frames", 0))
        < int(corridor.get("minimum_coherent_corridor_frames", 1))
        or float(corridor.get("fit_median_error_degrees", math.inf)) > 5.0
        or float(corridor.get("fit_maximum_error_degrees", math.inf)) > 15.0
    ):
        raise ValueError("Camera-registration corridor QA gate failed")
    if corridor_applied and constraint_mode == "local_line" and (
        float(
            corridor.get("base_corridor_conflict_degrees", {}).get(
                "minimum",
                -math.inf,
            )
        )
        < MINIMUM_SUSTAINED_CORRIDOR_CONFLICT_DEGREES
    ):
        raise ValueError("Camera-registration corridor QA gate failed")
    if corridor_applied and constraint_mode == "depth_progress":
        if (
            corridor.get("family_selection_mode")
            != "nearest_finite_segment_family"
            or int(corridor.get("evaluated_family_count", 0)) < 1
            or float(
                corridor.get(
                    "maximum_segment_distance_bbox_heights",
                    math.inf,
                )
            )
            > MAXIMUM_DEPTH_LINE_FAMILY_DISTANCE_BBOX_HEIGHTS
        ):
            raise ValueError("Camera-registration depth line QA gate failed")
        _validate_nearest_depth_line_family_evidence(corridor)
    trajectory_quality = corridor.get("trajectory", {})
    foot_path = trajectory_quality.get("foot_path_linearity", {})
    raw_heading = trajectory_quality.get("raw_horizon_heading_fit", {})
    base_heading = trajectory_quality.get("base_heading_fit", {})
    depth_progress = trajectory_quality.get("depth_progress", {})
    thresholds = trajectory_quality.get("thresholds", {})
    expected_thresholds = {
        "minimum_foot_path_primary_variance_fraction": (
            MINIMUM_FOOT_PATH_PRIMARY_VARIANCE_FRACTION
        ),
        "maximum_foot_path_residual_bbox_heights": (
            MAXIMUM_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS
        ),
        "maximum_raw_heading_residual_degrees": (
            MAXIMUM_RAW_HEADING_RESIDUAL_DEGREES
        ),
        "maximum_raw_heading_range_degrees": (
            MAXIMUM_RAW_HEADING_RANGE_DEGREES
        ),
        "minimum_suspicious_base_heading_residual_degrees": (
            MINIMUM_SUSPICIOUS_BASE_HEADING_RESIDUAL_DEGREES
        ),
        "minimum_suspicious_base_heading_range_degrees": (
            MINIMUM_SUSPICIOUS_BASE_HEADING_RANGE_DEGREES
        ),
        "minimum_sustained_corridor_conflict_degrees": (
            MINIMUM_SUSTAINED_CORRIDOR_CONFLICT_DEGREES
        ),
        "minimum_depth_foot_path_primary_variance_fraction": (
            MINIMUM_DEPTH_FOOT_PATH_PRIMARY_VARIANCE_FRACTION
        ),
        "maximum_depth_foot_path_residual_bbox_heights": (
            MAXIMUM_DEPTH_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS
        ),
        "minimum_raw_depth_displacement_bbox_heights": (
            MINIMUM_RAW_DEPTH_DISPLACEMENT_BBOX_HEIGHTS
        ),
        "maximum_base_depth_displacement_bbox_heights": (
            MAXIMUM_BASE_DEPTH_DISPLACEMENT_BBOX_HEIGHTS
        ),
        "maximum_base_to_raw_depth_ratio": MAXIMUM_BASE_TO_RAW_DEPTH_RATIO,
        "minimum_depth_collapse_target_fraction": (
            MINIMUM_DEPTH_COLLAPSE_TARGET_FRACTION
        ),
        "maximum_depth_heading_median_residual_degrees": (
            MAXIMUM_DEPTH_HEADING_MEDIAN_RESIDUAL_DEGREES
        ),
        "maximum_depth_heading_maximum_residual_degrees": (
            MAXIMUM_DEPTH_HEADING_MAXIMUM_RESIDUAL_DEGREES
        ),
        "maximum_depth_heading_range_degrees": (
            MAXIMUM_DEPTH_HEADING_RANGE_DEGREES
        ),
    }
    if depth_progress.get("eligible") is True:
        expected_thresholds.update(
            {
                "depth_line_family_bin_width_degrees": (
                    DEPTH_LINE_FAMILY_BIN_WIDTH_DEGREES
                ),
                "maximum_depth_line_family_seed_error_degrees": (
                    MAXIMUM_DEPTH_LINE_FAMILY_SEED_ERROR_DEGREES
                ),
                "maximum_depth_line_family_distance_bbox_heights": (
                    MAXIMUM_DEPTH_LINE_FAMILY_DISTANCE_BBOX_HEIGHTS
                ),
            }
        )
    if thresholds != expected_thresholds:
        raise ValueError("Camera-registration corridor thresholds changed")
    try:
        expected_subject_straight = bool(
            float(foot_path["pca_primary_variance_fraction"])
            >= MINIMUM_FOOT_PATH_PRIMARY_VARIANCE_FRACTION
            and float(
                foot_path["maximum_perpendicular_residual_bbox_heights"]
            )
            <= MAXIMUM_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS
            and float(raw_heading["maximum_residual_degrees"])
            <= MAXIMUM_RAW_HEADING_RESIDUAL_DEGREES
            and float(raw_heading["heading_range_degrees"])
            <= MAXIMUM_RAW_HEADING_RANGE_DEGREES
        )
        expected_base_suspicious = bool(
            float(base_heading["maximum_residual_degrees"])
            >= MINIMUM_SUSPICIOUS_BASE_HEADING_RESIDUAL_DEGREES
            and float(base_heading["heading_range_degrees"])
            >= MINIMUM_SUSPICIOUS_BASE_HEADING_RANGE_DEGREES
        )
        expected_depth_heading_coherent = bool(
            float(raw_heading["median_residual_degrees"])
            <= MAXIMUM_DEPTH_HEADING_MEDIAN_RESIDUAL_DEGREES
            and float(raw_heading["maximum_residual_degrees"])
            <= MAXIMUM_DEPTH_HEADING_MAXIMUM_RESIDUAL_DEGREES
            and float(raw_heading["heading_range_degrees"])
            <= MAXIMUM_DEPTH_HEADING_RANGE_DEGREES
        )
        expected_depth_eligible = bool(
            float(foot_path["pca_primary_variance_fraction"])
            >= MINIMUM_DEPTH_FOOT_PATH_PRIMARY_VARIANCE_FRACTION
            and float(
                foot_path["maximum_perpendicular_residual_bbox_heights"]
            )
            <= MAXIMUM_DEPTH_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS
            and expected_depth_heading_coherent
            and depth_progress["raw_depth_direction_consistent"] is True
            and float(depth_progress["collapsed_target_fraction"])
            >= MINIMUM_DEPTH_COLLAPSE_TARGET_FRACTION
            and float(
                depth_progress[
                    "minimum_raw_depth_displacement_bbox_heights"
                ]
            )
            >= MINIMUM_RAW_DEPTH_DISPLACEMENT_BBOX_HEIGHTS
            and float(
                depth_progress[
                    "maximum_base_depth_displacement_bbox_heights"
                ]
            )
            <= MAXIMUM_BASE_DEPTH_DISPLACEMENT_BBOX_HEIGHTS
            and float(depth_progress["maximum_base_to_raw_depth_ratio"])
            <= MAXIMUM_BASE_TO_RAW_DEPTH_RATIO
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Camera-registration corridor trajectory evidence is invalid"
        ) from exc
    if (
        trajectory_quality.get("subject_approximately_straight")
        is not expected_subject_straight
        or trajectory_quality.get("base_trajectory_suspicious")
        is not expected_base_suspicious
        or depth_progress.get("raw_heading_coherent")
        is not expected_depth_heading_coherent
        or depth_progress.get("eligible") is not expected_depth_eligible
    ):
        raise ValueError("Camera-registration corridor trajectory decision changed")
    if corridor_applied and not (
        (
            constraint_mode == "local_line"
            and expected_subject_straight
            and expected_base_suspicious
        )
        or (
            constraint_mode == "depth_progress"
            and expected_depth_eligible
        )
    ):
        raise ValueError("Camera-registration corridor was applied outside its scope")
    if not corridor_applied and (
        (
            corridor.get("reason")
            == "subject_trajectory_not_approximately_straight"
            and (expected_subject_straight or expected_depth_eligible)
        )
        or (
            corridor.get("reason") == "base_trajectory_not_suspicious"
            and (
                not expected_subject_straight
                or expected_base_suspicious
                or expected_depth_eligible
            )
        )
    ):
        raise ValueError("Camera-registration preserved-base reason changed")

    adjacent_matrices = []
    adjacent_fields = (
        "matches",
        "inliers",
        "inlier_ratio",
        "median_error_at_960px",
        "mapped_image_area_ratio",
        "center_translation_at_960px",
        "selected_foot_local_scale_minimum",
        "selected_foot_local_scale_maximum",
        "selected_foot_local_anisotropy",
    )
    for index, item in enumerate(adjacent):
        if (
            item.get("from_input_index") != index + 2
            or item.get("to_input_index") != index + 1
        ):
            raise ValueError("Camera-registration adjacent index order changed")
        matrix = np.asarray(
            item.get("next_to_previous_homography"),
            dtype=float,
        )
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or not math.isclose(
                float(matrix[2, 2]),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ValueError("Camera-registration adjacent matrix is invalid")
        selected_next_foot = tuple(
            float(value) for value in item.get("selected_next_foot", [])
        )
        if len(selected_next_foot) != 2:
            raise ValueError("Camera-registration adjacent foot changed")
        if (
            int(item["matches"]) < 24
            or int(item["inliers"]) < 18
            or float(item["inlier_ratio"]) < 0.40
            or float(item["median_error_at_960px"]) > 2.5
            or not 0.75
            <= float(item["mapped_image_area_ratio"])
            <= 1.33
            or float(item["center_translation_at_960px"]) > 60.0
            or not 0.75
            <= float(item["selected_foot_local_scale_minimum"])
            <= 1.33
            or not 0.75
            <= float(item["selected_foot_local_scale_maximum"])
            <= 1.33
            or float(item["selected_foot_local_anisotropy"]) > 1.33
        ):
            raise ValueError("Camera-registration adjacent QA gate failed")
        adjacent_matrices.append(matrix)

    horizon_fields = (
        "mapped_image_area_ratio",
        "center_translation_at_960px",
        "selected_foot_local_scale_minimum",
        "selected_foot_local_scale_maximum",
        "selected_foot_local_anisotropy",
    )
    trajectory_fields = (
        "camera_compensation_x_px",
        "camera_compensation_y_px",
        "normalized_compensated_displacement",
        "compensated_current_future_iou",
    )
    raw_heading_to_corridor_angles = []
    for index, (horizon_item, item) in enumerate(zip(horizon, trajectories)):
        if (
            horizon_item.get("from_input_index")
            != index + defaults.FUTURE_HORIZON_RAW_FRAMES + 1
            or horizon_item.get("to_input_index") != index + 1
        ):
            raise ValueError("Camera-registration horizon index order changed")
        base_expected = np.eye(3, dtype=float)
        for matrix in adjacent_matrices[
            index : index + defaults.FUTURE_HORIZON_RAW_FRAMES
        ]:
            base_expected = base_expected @ matrix
            base_expected /= base_expected[2, 2]
        corridor_item = corridor_targets[index] if corridor_applied else None
        expected = base_expected
        correction = None
        if corridor_applied:
            if corridor_item.get("target_index") != index + 1:
                raise ValueError(
                    "Camera-registration corridor target order changed"
                )
            correction = np.asarray(
                corridor_item.get("full_layer_translation_correction"),
                dtype=float,
            )
            if correction.shape != (2,) or not np.isfinite(correction).all():
                raise ValueError("Camera-registration corridor correction changed")
            translation = np.eye(3, dtype=float)
            translation[0, 2] = correction[0]
            translation[1, 2] = correction[1]
            expected = translation @ base_expected
            expected /= expected[2, 2]
            corridor_matrix = np.asarray(
                corridor_item.get("corrected_future_to_current_homography"),
                dtype=float,
            )
            if (
                corridor_matrix.shape != (3, 3)
                or not np.allclose(
                    corridor_matrix,
                    expected,
                    rtol=0.0,
                    atol=1e-12,
                )
            ):
                raise ValueError("Camera-registration corridor matrix changed")
        observed = np.asarray(
            horizon_item.get("future_to_current_homography"),
            dtype=float,
        )
        if (
            observed.shape != (3, 3)
            or not np.isfinite(observed).all()
            or not math.isclose(
                float(observed[2, 2]),
                1.0,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ValueError("Camera-registration horizon homography is invalid")
        if not np.allclose(observed, expected, rtol=0.0, atol=1e-12):
            raise ValueError("Camera-registration horizon composition changed")
        selected_future_foot = tuple(
            float(value)
            for value in horizon_item.get("selected_future_foot", [])
        )
        if len(selected_future_foot) != 2:
            raise ValueError("Camera-registration selected future foot changed")
        if (
            not 0.25
            <= float(horizon_item["mapped_image_area_ratio"])
            <= 4.0
            or float(horizon_item["center_translation_at_960px"]) > 300.0
            or not 0.40
            <= float(horizon_item["selected_foot_local_scale_minimum"])
            <= 2.50
            or not 0.40
            <= float(horizon_item["selected_foot_local_scale_maximum"])
            <= 2.50
            or float(horizon_item["selected_foot_local_anisotropy"]) > 2.0
        ):
            raise ValueError("Camera-registration horizon QA gate failed")

        corners = np.asarray(
            [[0.0, 0.0], [640.0, 0.0], [640.0, 360.0], [0.0, 360.0]],
            dtype=float,
        )
        mapped_corners = np.asarray(
            [transform_point(tuple(point), observed) for point in corners],
            dtype=float,
        )
        if not cv2.isContourConvex(mapped_corners.astype(np.float32)):
            raise ValueError("Camera-registration mapped image is not convex")
        expected_area_ratio = abs(
            float(cv2.contourArea(mapped_corners.astype(np.float32)))
        ) / float(640 * 360)
        expected_center_translation = math.dist(
            (320.0, 180.0),
            transform_point((320.0, 180.0), observed),
        ) * (960.0 / 640.0)
        expected_scale_minimum, expected_scale_maximum, expected_anisotropy = (
            _homography_local_metrics(
                observed,
                selected_future_foot,
            )
        )
        recomputed = {
            "mapped_image_area_ratio": expected_area_ratio,
            "center_translation_at_960px": expected_center_translation,
            "selected_foot_local_scale_minimum": expected_scale_minimum,
            "selected_foot_local_scale_maximum": expected_scale_maximum,
            "selected_foot_local_anisotropy": expected_anisotropy,
        }
        if any(
            not math.isclose(
                float(horizon_item[field]),
                expected,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            for field, expected in recomputed.items()
        ):
            raise ValueError("Camera-registration horizon metrics changed")

        if (
            item.get("target_index") != index + 1
            or item.get("current_input_index") != index + 1
            or item.get("future_input_index")
            != index + defaults.FUTURE_HORIZON_RAW_FRAMES + 1
        ):
            raise ValueError("Camera-registration trajectory index order changed")
        trajectory_matrix = np.asarray(
            item.get("future_to_current_homography"),
            dtype=float,
        )
        if (
            trajectory_matrix.shape != (3, 3)
            or not np.isfinite(trajectory_matrix).all()
        ):
            raise ValueError("Camera-registration trajectory matrix is invalid")
        if not np.allclose(
            trajectory_matrix,
            observed,
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("Camera-registration trajectory homography changed")
        current_foot = tuple(
            float(value) for value in item.get("current_foot", [])
        )
        future_raw_foot = tuple(
            float(value) for value in item.get("future_raw_foot", [])
        )
        mapped_future_foot = tuple(
            float(value) for value in item.get("mapped_future_foot", [])
        )
        if (
            len(current_foot) != 2
            or future_raw_foot != selected_future_foot
            or len(mapped_future_foot) != 2
        ):
            raise ValueError("Camera-registration trajectory feet changed")
        expected_mapped_foot = transform_point(future_raw_foot, observed)
        if not np.allclose(
            mapped_future_foot,
            expected_mapped_foot,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError("Camera-registration mapped future foot changed")
        if corridor_applied:
            corridor_current_foot = tuple(
                float(value)
                for value in corridor_item.get("current_foot", [])
            )
            corridor_future_foot = tuple(
                float(value)
                for value in corridor_item.get("future_raw_foot", [])
            )
            corridor_base_foot = tuple(
                float(value)
                for value in corridor_item.get("base_mapped_foot", [])
            )
            corridor_constrained_foot = tuple(
                float(value)
                for value in corridor_item.get("constrained_foot", [])
            )
            expected_base_foot = transform_point(
                future_raw_foot,
                base_expected,
            )
            if (
                corridor_current_foot != current_foot
                or corridor_future_foot != future_raw_foot
                or len(corridor_base_foot) != 2
                or len(corridor_constrained_foot) != 2
                or not np.allclose(
                    corridor_base_foot,
                    expected_base_foot,
                    rtol=0.0,
                    atol=1e-9,
                )
                or not np.allclose(
                    corridor_constrained_foot,
                    mapped_future_foot,
                    rtol=0.0,
                    atol=1e-9,
                )
            ):
                raise ValueError("Camera-registration corridor feet changed")
            expected_progress = math.dist(
                current_foot,
                expected_base_foot,
            )
            if not math.isclose(
                float(corridor_item["preserved_progress_px"]),
                expected_progress,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "Camera-registration corridor progress changed"
                )
            expected_predicted_angle = (
                float(corridor["fit_intercept_degrees"])
                + float(corridor["fit_slope_degrees_per_frame"]) * index
            ) % 180.0
            if not math.isclose(
                float(corridor_item["predicted_corridor_angle_degrees"]),
                expected_predicted_angle,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "Camera-registration corridor direction changed"
                )
            expected_direction = np.asarray(
                [
                    math.cos(math.radians(expected_predicted_angle)),
                    math.sin(math.radians(expected_predicted_angle)),
                ],
                dtype=float,
            )
            raw_vector = np.asarray(future_raw_foot) - np.asarray(current_foot)
            if float(np.dot(expected_direction, raw_vector)) < 0.0:
                expected_direction *= -1.0
            observed_direction = np.asarray(
                corridor_item.get("oriented_corridor_direction"),
                dtype=float,
            )
            target_constraint_mode = corridor_item.get("constraint_mode")
            if constraint_mode == "depth_progress":
                raw_predicted_angle = (
                    float(raw_heading["fit_intercept_degrees"])
                    + float(raw_heading["fit_slope_degrees_per_frame"])
                    * index
                ) % 180.0
                observed_raw_predicted_angle = float(
                    corridor_item.get(
                        "raw_heading_predicted_angle_degrees",
                        math.nan,
                    )
                )
                raw_direction = np.asarray(
                    [
                        math.cos(math.radians(raw_predicted_angle)),
                        math.sin(math.radians(raw_predicted_angle)),
                    ],
                    dtype=float,
                )
                if float(np.dot(raw_direction, raw_vector)) < 0.0:
                    raw_direction *= -1.0
                expected_angle_difference = math.degrees(
                    math.acos(
                        float(
                            np.clip(
                                np.dot(raw_direction, expected_direction),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                )
                observed_angle_difference = float(
                    corridor_item.get(
                        "raw_heading_to_corridor_angle_degrees",
                        math.nan,
                    )
                )
                if (
                    corridor_item.get("direction_source")
                    != "stable_local_line_family"
                    or not math.isclose(
                        observed_raw_predicted_angle,
                        raw_predicted_angle,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                    or not math.isclose(
                        observed_angle_difference,
                        expected_angle_difference,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                ):
                    raise ValueError(
                        "Camera-registration depth corridor provenance changed"
                    )
                raw_heading_to_corridor_angles.append(
                    expected_angle_difference
                )
            expected_constrained_foot = (
                np.asarray(current_foot)
                + expected_direction * expected_progress
            )
            if (
                observed_direction.shape != (2,)
                or not np.allclose(
                    observed_direction,
                    expected_direction,
                    rtol=0.0,
                    atol=1e-9,
                )
                or not np.allclose(
                    corridor_constrained_foot,
                    expected_constrained_foot,
                    rtol=0.0,
                    atol=1e-9,
                )
                or (
                    constraint_mode == "depth_progress"
                    and target_constraint_mode != "depth_progress"
                )
                or (
                    constraint_mode == "local_line"
                    and target_constraint_mode not in {None, "local_line"}
                )
            ):
                raise ValueError(
                    "Camera-registration oriented corridor direction changed"
                )
            correction_magnitude = float(np.linalg.norm(correction))
            if (
                not math.isclose(
                    float(
                        corridor_item[
                            "full_layer_translation_correction_magnitude_px"
                        ]
                    ),
                    correction_magnitude,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
                or correction_magnitude
                > float(corridor_item["maximum_correction_px"])
                or (
                    constraint_mode == "local_line"
                    and float(
                        corridor_item[
                            "base_corridor_angular_error_degrees"
                        ]
                    )
                    < MINIMUM_SUSTAINED_CORRIDOR_CONFLICT_DEGREES
                )
            ):
                raise ValueError(
                    "Camera-registration corridor magnitude changed"
                )
        expected_compensation_x = mapped_future_foot[0] - future_raw_foot[0]
        expected_compensation_y = mapped_future_foot[1] - future_raw_foot[1]
        if (
            not math.isclose(
                float(item["camera_compensation_x_px"]),
                expected_compensation_x,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or not math.isclose(
                float(item["camera_compensation_y_px"]),
                expected_compensation_y,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        ):
            raise ValueError("Camera-registration compensation vector changed")

    summary_sources = {
        **{
            f"adjacent_{field}": [float(item[field]) for item in adjacent]
            for field in adjacent_fields
        },
        **{
            f"horizon_{field}": [float(item[field]) for item in horizon]
            for field in horizon_fields
        },
        **{
            field: [float(item[field]) for item in trajectories]
            for field in trajectory_fields
        },
    }
    for field, values in summary_sources.items():
        observed_range = registration.get(field, {})
        if (
            not math.isclose(
                float(observed_range.get("minimum")),
                min(values),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or not math.isclose(
                float(observed_range.get("maximum")),
                max(values),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise ValueError(
                f"Camera-registration {field} summary does not match evidence"
            )
    if constraint_mode == "depth_progress":
        observed_summary = corridor.get(
            "raw_heading_to_corridor_degrees",
            {},
        )
        expected_summary = {
            "minimum": min(raw_heading_to_corridor_angles),
            "median": float(np.median(raw_heading_to_corridor_angles)),
            "maximum": max(raw_heading_to_corridor_angles),
        }
        if any(
            not math.isclose(
                float(observed_summary.get(field, math.nan)),
                value,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            for field, value in expected_summary.items()
        ):
            raise ValueError(
                "Camera-registration depth corridor summary changed"
            )


def audit_candidate_renderability(config: dict, raw_root: Path) -> dict:
    """Exercise every unencoded target frame using the exact production renderer."""
    from PIL import Image

    frame_dir = resolve_frame_dir(raw_root, config["split"], config["sequence"])
    gt_path = resolve_gt_path(raw_root, config["split"])
    annotations = load_track_annotations(
        gt_path,
        config["sequence"],
        int(config["track_id"]),
    )
    start = int(config["raw_frame_start"])
    input_count = int(config["raw_frame_count"])
    target_count = int(config["rendered_frame_count"])
    horizon = int(config["future_horizon_raw_frames"])
    width, height = int(config["output_width"]), int(config["output_height"])

    first = Image.open(frame_path(frame_dir, start)).convert("RGB")
    sx, sy = width / first.width, height / first.height
    resized_sources = [
        Image.open(frame_path(frame_dir, frame_no))
        .convert("RGB")
        .resize((width, height), Image.Resampling.LANCZOS)
        for frame_no in range(start, start + input_count)
    ]
    selected_boxes = [
        annotations[frame_no].bbox.scaled(sx, sy)
        for frame_no in range(start, start + input_count)
    ]
    pedestrian_boxes = load_pedestrian_boxes(
        gt_path,
        config["sequence"],
        range(start, start + input_count),
    )
    moving_boxes = [
        [
            box.scaled(sx, sy)
            for box in pedestrian_boxes[frame_no]
        ]
        for frame_no in range(start, start + input_count)
    ]
    human_mattes = human_video_mattes(resized_sources, selected_boxes)
    matte_quality = validate_future_person_mattes(
        human_mattes[horizon : horizon + target_count],
        selected_boxes[horizon : horizon + target_count],
    )
    camera_transforms, registration_quality = (
        camera_compensated_future_transforms(
            resized_sources,
            selected_boxes,
            moving_boxes,
            horizon,
            target_count,
        )
    )
    for offset, frame_no in enumerate(range(start, start + target_count)):
        current = annotations[frame_no].bbox.scaled(sx, sy)
        future_no = frame_no + horizon
        future = annotations[future_no].bbox.scaled(sx, sy)
        marked = draw_input_frame(resized_sources[offset], current)
        try:
            target = draw_target_frame(
                marked,
                resized_sources[offset + horizon],
                human_mattes[offset + horizon],
                current,
                future,
                1.0,
                camera_transforms[offset],
            )
            displayed_future = transform_box(
                future,
                camera_transforms[offset],
            )
            validate_target_frame(marked, target, current, displayed_future)
        except Exception as exc:
            raise ValueError(
                f"target_raw_frame={frame_no}, future_raw_frame={future_no}: {exc}"
            ) from exc
    return {
        "target_frames_checked": target_count,
        "first_target_raw_frame": start,
        "last_target_raw_frame": start + target_count - 1,
        "human_matting": matte_quality,
        "camera_registration": registration_quality,
    }


def summarize_results(results: list[dict], expected: int) -> dict:
    statuses = Counter(result["status"] for result in results)
    failure_reasons = Counter(
        result["reason"]
        for result in results
        if result["status"] == "failed"
    )
    by_sequence: dict[str, dict] = {}
    for result in results:
        sequence = result["sequence"]
        sequence_counts = by_sequence.setdefault(
            sequence,
            {"processed": 0, "passed": 0, "failed": 0, "audit_error": 0},
        )
        sequence_counts["processed"] += 1
        sequence_counts[result["status"]] += 1
    processed = len(results)
    return {
        "expected": expected,
        "processed": processed,
        "remaining": expected - processed,
        "passed": statuses["passed"],
        "failed": statuses["failed"],
        "audit_error": statuses["audit_error"],
        "failure_reasons": dict(sorted(failure_reasons.items())),
        "by_sequence": dict(sorted(by_sequence.items())),
    }


def build_report(
    population_audit: Path,
    population_report: dict,
    configs: list[dict],
    results: list[dict],
) -> dict:
    summary = summarize_results(results, len(configs))
    complete = summary["processed"] == len(configs) and summary["audit_error"] == 0
    return {
        "schema": RENDERABILITY_AUDIT_SCHEMA,
        "status": "complete" if complete else "incomplete",
        "updated_at": utc_now(),
        "source_population": {
            "schema": population_report["schema"],
            "sha256": file_sha256(population_audit),
            "groundtruth_sha256": population_report["groundtruth"]["sha256"],
            "annotation_eligible_candidates": len(configs),
        },
        "renderer": {
            "pipeline_version": defaults.PIPELINE_VERSION,
            "rvm_model_sha256": RVM_MODEL_SHA256,
            "human_matting_method": HUMAN_MATTING_METHOD,
            "device": "cpu",
            "scope": RENDERABILITY_SCOPE,
            "camera_registration_method": CAMERA_REGISTRATION_METHOD,
            "camera_moving_mask_policy": CAMERA_MOVING_MASK_POLICY,
            "corridor_constraint_method": CORRIDOR_CONSTRAINT_METHOD,
        },
        "summary": summary,
        "results": sorted(results, key=lambda result: result["sample_number"]),
    }


def write_report_atomic(path: Path, report: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        dir=path.parent,
        delete=False,
    ) as handle:
        staged = Path(handle.name)
        json.dump(report, handle, indent=2)
        handle.write("\n")
        handle.flush()
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def load_checkpoint(
    output: Path,
    population_audit: Path,
    population_report: dict,
) -> list[dict]:
    if not output.exists():
        return []
    report = json.loads(output.read_text(encoding="utf-8"))
    if report.get("schema") != RENDERABILITY_AUDIT_SCHEMA:
        raise ValueError("Unsupported Task 108 renderability-audit checkpoint schema")
    source = report.get("source_population", {})
    if source.get("sha256") != file_sha256(population_audit):
        raise ValueError("Renderability checkpoint population-audit SHA-256 changed")
    if source.get("groundtruth_sha256") != population_report["groundtruth"]["sha256"]:
        raise ValueError("Renderability checkpoint ground-truth SHA-256 changed")
    renderer = report.get("renderer", {})
    if renderer.get("pipeline_version") != defaults.PIPELINE_VERSION:
        raise ValueError("Renderability checkpoint pipeline version changed")
    if renderer.get("rvm_model_sha256") != RVM_MODEL_SHA256:
        raise ValueError("Renderability checkpoint RVM model SHA-256 changed")
    if renderer.get("human_matting_method") != HUMAN_MATTING_METHOD:
        raise ValueError("Renderability checkpoint human-matting method changed")
    if renderer.get("camera_registration_method") != CAMERA_REGISTRATION_METHOD:
        raise ValueError("Renderability checkpoint camera-registration method changed")
    if renderer.get("camera_moving_mask_policy") != CAMERA_MOVING_MASK_POLICY:
        raise ValueError("Renderability checkpoint camera-moving-mask policy changed")
    if renderer.get("corridor_constraint_method") != CORRIDOR_CONSTRAINT_METHOD:
        raise ValueError("Renderability checkpoint corridor method changed")
    return list(report.get("results", []))


def merge_renderability_checkpoints(
    *,
    inputs: list[Path],
    population_audit: Path,
    pinned_configs: list[dict],
    require_complete: bool = True,
) -> dict:
    if not inputs:
        raise ValueError("At least one renderability checkpoint is required")
    population_audit = Path(population_audit)
    population_report = json.loads(population_audit.read_text(encoding="utf-8"))
    configs = build_population_configs(population_report, pinned_configs)
    expected_by_number = {
        int(config["sample_number"]): config["candidate_id"] for config in configs
    }
    merged_by_number: dict[int, dict] = {}
    for path in inputs:
        for result in load_checkpoint(Path(path), population_audit, population_report):
            sample_number = int(result["sample_number"])
            expected_candidate = expected_by_number.get(sample_number)
            if expected_candidate != result.get("candidate_id"):
                raise ValueError(
                    f"Renderability checkpoint sample {sample_number} candidate changed"
                )
            previous = merged_by_number.get(sample_number)
            if previous is not None and previous != result:
                raise ValueError(
                    f"Conflicting renderability results for sample {sample_number}"
                )
            merged_by_number[sample_number] = result

    results = [merged_by_number[number] for number in sorted(merged_by_number)]
    report = build_report(
        population_audit,
        population_report,
        configs,
        results,
    )
    if require_complete and report["status"] != "complete":
        summary = report["summary"]
        raise ValueError(
            "Merged renderability audit is incomplete "
            f"(processed={summary['processed']}, expected={summary['expected']}, "
            f"audit_error={summary['audit_error']})"
        )
    return report


def validate_complete_renderability_report(
    report: dict,
    *,
    population_audit: Path,
    population_report: dict,
    configs: list[dict],
    expected_pipeline_version: str | None = None,
) -> None:
    if report.get("schema") != RENDERABILITY_AUDIT_SCHEMA:
        raise ValueError("Unsupported Task 108 renderability-audit schema")
    if report.get("status") != "complete":
        raise ValueError("Task 108 renderability audit must be complete")
    source = report.get("source_population", {})
    if source.get("schema") != population_report["schema"]:
        raise ValueError("Renderability audit population schema changed")
    if source.get("sha256") != file_sha256(population_audit):
        raise ValueError("Renderability audit population SHA-256 changed")
    if source.get("groundtruth_sha256") != population_report["groundtruth"]["sha256"]:
        raise ValueError("Renderability audit ground-truth SHA-256 changed")
    if source.get("annotation_eligible_candidates") != len(configs):
        raise ValueError("Renderability audit eligible-candidate count changed")
    renderer = report.get("renderer", {})
    pipeline_version = expected_pipeline_version or defaults.PIPELINE_VERSION
    if renderer.get("pipeline_version") != pipeline_version:
        raise ValueError("Renderability audit pipeline version changed")
    if renderer.get("rvm_model_sha256") != RVM_MODEL_SHA256:
        raise ValueError("Renderability audit RVM model SHA-256 changed")
    if (
        pipeline_version == defaults.PIPELINE_VERSION
        and renderer.get("human_matting_method") != HUMAN_MATTING_METHOD
    ):
        raise ValueError("Renderability audit human-matting method changed")
    if renderer.get("device") != "cpu":
        raise ValueError("Renderability audit must use the fixed CPU renderer")
    if renderer.get("scope") != RENDERABILITY_SCOPE:
        raise ValueError("Renderability audit target-frame scope changed")
    if (
        pipeline_version == defaults.PIPELINE_VERSION
        and renderer.get("camera_registration_method")
        != CAMERA_REGISTRATION_METHOD
    ):
        raise ValueError("Renderability audit camera-registration method changed")
    if (
        pipeline_version == defaults.PIPELINE_VERSION
        and renderer.get("camera_moving_mask_policy")
        != CAMERA_MOVING_MASK_POLICY
    ):
        raise ValueError("Renderability audit camera-moving-mask policy changed")
    if (
        pipeline_version == defaults.PIPELINE_VERSION
        and renderer.get("corridor_constraint_method")
        != CORRIDOR_CONSTRAINT_METHOD
    ):
        raise ValueError("Renderability audit corridor method changed")

    expected_by_number = {
        int(config["sample_number"]): config for config in configs
    }
    results = list(report.get("results", []))
    observed_numbers = [int(result["sample_number"]) for result in results]
    if observed_numbers != list(range(1, len(configs) + 1)):
        raise ValueError("Renderability audit sample-number coverage or order changed")
    for result in results:
        sample_number = int(result["sample_number"])
        expected = expected_by_number[sample_number]
        if result.get("candidate_id") != expected["candidate_id"]:
            raise ValueError(
                f"Renderability audit candidate changed for sample {sample_number}"
            )
        identity_fields = {
            "sequence": str(expected["sequence"]),
            "track_id": int(expected["track_id"]),
            "raw_frame_start": int(expected["raw_frame_start"]),
        }
        if any(result.get(key) != value for key, value in identity_fields.items()):
            raise ValueError(
                f"Renderability audit source identity changed for sample {sample_number}"
            )
        status = result.get("status")
        if status not in {"passed", "failed"}:
            raise ValueError(
                f"Renderability audit sample {sample_number} has invalid status"
            )
        if status == "passed":
            start = int(expected["raw_frame_start"])
            target_count = int(expected["rendered_frame_count"])
            expected_frame_evidence = {
                "target_frames_checked": target_count,
                "first_target_raw_frame": start,
                "last_target_raw_frame": start + target_count - 1,
            }
            if any(
                result.get(key) != value
                for key, value in expected_frame_evidence.items()
            ):
                raise ValueError(
                    f"Renderability audit pass frame evidence changed for sample "
                    f"{sample_number}"
                )
            registration = result.get("camera_registration", {})
            if (
                pipeline_version == defaults.PIPELINE_VERSION
                and (
                    registration.get("method") != CAMERA_REGISTRATION_METHOD
                    or registration.get("adjacent_pairs_checked")
                    != defaults.INPUT_FRAME_COUNT - 1
                    or registration.get("composed_horizons_checked")
                    != defaults.TARGET_FRAME_COUNT
                )
            ):
                raise ValueError(
                    f"Renderability audit pass camera evidence changed for sample "
                    f"{sample_number}"
                )
            if pipeline_version == defaults.PIPELINE_VERSION:
                validate_human_matting_evidence(
                    result.get("human_matting", {})
                )
                validate_camera_registration_evidence(registration)
        elif (
            result.get("reason") not in _CANDIDATE_FAILURE_REASONS
            or not result.get("error")
        ):
            raise ValueError(
                f"Renderability audit sample {sample_number} lacks valid failure evidence"
            )
    if report.get("summary") != summarize_results(results, len(configs)):
        raise ValueError("Renderability audit summary does not match its results")


def build_renderable_configs(
    report: dict,
    *,
    population_audit: Path,
    population_report: dict,
    configs: list[dict],
) -> list[dict]:
    """Filter the structural population to RVM passes and assign contiguous sample IDs."""
    validate_complete_renderability_report(
        report,
        population_audit=population_audit,
        population_report=population_report,
        configs=configs,
    )
    by_number = {
        int(result["sample_number"]): result for result in report["results"]
    }
    renderable: list[dict] = []
    for config in configs:
        structural_number = int(config["sample_number"])
        if by_number[structural_number]["status"] != "passed":
            continue
        filtered = dict(config)
        filtered["annotation_audit_sample_number"] = structural_number
        filtered["sample_number"] = len(renderable) + 1
        renderable.append(filtered)
    if not renderable:
        raise ValueError("Task 108 renderability audit contains no producible candidates")
    return renderable


def run_renderability_audit(
    *,
    population_audit: Path,
    pinned_configs: list[dict],
    raw_root: Path,
    output: Path,
    ensure_raw,
    sample_numbers: list[int] | None = None,
) -> dict:
    population_audit = Path(population_audit)
    population_report = json.loads(population_audit.read_text(encoding="utf-8"))
    all_configs = build_population_configs(population_report, pinned_configs)
    if sample_numbers:
        if len(sample_numbers) != len(set(sample_numbers)):
            raise ValueError("--sample-number values must be unique")
        if min(sample_numbers) < 1 or max(sample_numbers) > len(all_configs):
            raise ValueError(
                f"--sample-number must be between 1 and {len(all_configs)}"
            )
        selected = [all_configs[number - 1] for number in sorted(sample_numbers)]
    else:
        selected = all_configs

    results = load_checkpoint(output, population_audit, population_report)
    completed = {result["candidate_id"] for result in results}
    for index, config in enumerate(selected, start=1):
        if config["candidate_id"] in completed:
            continue
        base = {
            "sample_number": int(config["sample_number"]),
            "candidate_id": config["candidate_id"],
            "sequence": config["sequence"],
            "track_id": int(config["track_id"]),
            "raw_frame_start": int(config["raw_frame_start"]),
        }
        try:
            ensure_raw(config)
            validate_inputs(config, raw_root)
            checked = audit_candidate_renderability(config, raw_root)
        except Exception as exc:
            reason = classify_candidate_failure(exc)
            if reason is None:
                result = {
                    **base,
                    "status": "audit_error",
                    "reason": "infrastructure_or_contract_error",
                    "error": str(exc),
                }
                results.append(result)
                report = build_report(
                    population_audit,
                    population_report,
                    all_configs,
                    results,
                )
                write_report_atomic(output, report)
                raise RuntimeError(
                    f"Renderability audit stopped at sample {config['sample_number']} "
                    f"({config['candidate_id']}): {exc}"
                ) from exc
            result = {
                **base,
                "status": "failed",
                "reason": reason,
                "error": str(exc),
            }
        else:
            result = {**base, "status": "passed", **checked}
        results.append(result)
        report = build_report(
            population_audit,
            population_report,
            all_configs,
            results,
        )
        write_report_atomic(output, report)
        print(
            f"[{index}/{len(selected)}] {result['status'].upper()} "
            f"sample={config['sample_number']} candidate={config['candidate_id']}",
            flush=True,
        )
    return build_report(
        population_audit,
        population_report,
        all_configs,
        results,
    )
