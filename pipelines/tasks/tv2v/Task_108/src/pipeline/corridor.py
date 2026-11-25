"""Fail-closed local walking-corridor constraint for camera-compensated edits."""

from __future__ import annotations

import math


CORRIDOR_CONSTRAINT_METHOD = (
    "conditional-temporally-fitted-motion-or-line-corridor-translation/6"
)
MINIMUM_FOOT_PATH_PRIMARY_VARIANCE_FRACTION = 0.995
MAXIMUM_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS = 0.15
MAXIMUM_RAW_HEADING_RESIDUAL_DEGREES = 3.0
MAXIMUM_RAW_HEADING_RANGE_DEGREES = 10.0
MINIMUM_SUSPICIOUS_BASE_HEADING_RESIDUAL_DEGREES = 15.0
MINIMUM_SUSPICIOUS_BASE_HEADING_RANGE_DEGREES = 45.0
MINIMUM_SUSTAINED_CORRIDOR_CONFLICT_DEGREES = 45.0
MINIMUM_DEPTH_FOOT_PATH_PRIMARY_VARIANCE_FRACTION = 0.985
MAXIMUM_DEPTH_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS = 0.15
MINIMUM_RAW_DEPTH_DISPLACEMENT_BBOX_HEIGHTS = 0.20
MAXIMUM_BASE_DEPTH_DISPLACEMENT_BBOX_HEIGHTS = 0.08
MAXIMUM_BASE_TO_RAW_DEPTH_RATIO = 0.20
MINIMUM_DEPTH_COLLAPSE_TARGET_FRACTION = 1.0
MAXIMUM_DEPTH_HEADING_MEDIAN_RESIDUAL_DEGREES = 6.0
MAXIMUM_DEPTH_HEADING_MAXIMUM_RESIDUAL_DEGREES = 12.0
MAXIMUM_DEPTH_HEADING_RANGE_DEGREES = 25.0
DEPTH_LINE_FAMILY_BIN_WIDTH_DEGREES = 6.0
MAXIMUM_DEPTH_LINE_FAMILY_SEED_ERROR_DEGREES = 12.0
MAXIMUM_DEPTH_LINE_FAMILY_DISTANCE_BBOX_HEIGHTS = 3.5


def _angle_difference_degrees(first: float, second: float) -> float:
    difference = abs(first - second) % 180.0
    return min(difference, 180.0 - difference)


def _directed_vector_difference_degrees(first, second) -> float:
    import numpy as np

    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-9:
        raise ValueError("Corridor constraint trajectory has zero progress")
    cosine = float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _heading_fit(vectors) -> dict:
    import numpy as np

    headings = []
    for vector in vectors:
        vector = np.asarray(vector, dtype=np.float64)
        if float(np.linalg.norm(vector)) <= 1e-6:
            raise ValueError("Corridor constraint trajectory has zero progress")
        headings.append(math.atan2(float(vector[1]), float(vector[0])))
    unwrapped = np.degrees(np.unwrap(np.asarray(headings, dtype=np.float64)))
    indices = np.arange(len(unwrapped), dtype=np.float64)
    coefficients = np.polyfit(indices, unwrapped, 1)
    residuals = np.abs(unwrapped - np.polyval(coefficients, indices))
    return {
        "fit_slope_degrees_per_frame": float(coefficients[0]),
        "fit_intercept_degrees": float(coefficients[1]),
        "median_residual_degrees": float(np.median(residuals)),
        "maximum_residual_degrees": float(np.max(residuals)),
        "heading_range_degrees": float(np.max(unwrapped) - np.min(unwrapped)),
    }


def _foot_path_linearity(selected_boxes) -> dict:
    import numpy as np

    points = np.asarray([box.foot for box in selected_boxes], dtype=np.float64)
    centered = points - np.mean(points, axis=0)
    _, singular_values, right = np.linalg.svd(centered, full_matrices=False)
    direction = right[0]
    perpendicular = np.asarray([-direction[1], direction[0]], dtype=np.float64)
    residuals = np.abs(centered @ perpendicular)
    median_height = float(np.median([box.h for box in selected_boxes]))
    if median_height <= 1e-6:
        raise ValueError("Corridor constraint pedestrian height is invalid")
    total_variance = float(np.sum(singular_values**2))
    primary_fraction = (
        float(singular_values[0] ** 2 / total_variance)
        if total_variance > 1e-9
        else 0.0
    )
    return {
        "pca_primary_variance_fraction": primary_fraction,
        "median_perpendicular_residual_px": float(np.median(residuals)),
        "maximum_perpendicular_residual_px": float(np.max(residuals)),
        "median_perpendicular_residual_bbox_heights": (
            float(np.median(residuals)) / median_height
        ),
        "maximum_perpendicular_residual_bbox_heights": (
            float(np.max(residuals)) / median_height
        ),
    }


def assess_subject_trajectory(selected_boxes, horizon: int) -> dict:
    """Classify raw annotation motion before any camera-model refinement."""
    if horizon < 1 or len(selected_boxes) <= horizon:
        raise ValueError("Corridor subject assessment input lengths changed")
    target_count = len(selected_boxes) - horizon
    raw_vectors = []
    for index in range(target_count):
        current = selected_boxes[index]
        future = selected_boxes[index + horizon]
        raw_vectors.append(
            (
                future.foot[0] - current.foot[0],
                future.foot[1] - current.foot[1],
            )
        )
    foot_path = _foot_path_linearity(selected_boxes)
    raw_heading = _heading_fit(raw_vectors)
    subject_straight = bool(
        foot_path["pca_primary_variance_fraction"]
        >= MINIMUM_FOOT_PATH_PRIMARY_VARIANCE_FRACTION
        and foot_path["maximum_perpendicular_residual_bbox_heights"]
        <= MAXIMUM_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS
        and raw_heading["maximum_residual_degrees"]
        <= MAXIMUM_RAW_HEADING_RESIDUAL_DEGREES
        and raw_heading["heading_range_degrees"]
        <= MAXIMUM_RAW_HEADING_RANGE_DEGREES
    )
    return {
        "foot_path_linearity": foot_path,
        "raw_horizon_heading_fit": raw_heading,
        "subject_approximately_straight": subject_straight,
    }


def _assess_depth_progress_collapse(
    selected_boxes,
    raw_vectors,
    base_vectors,
    foot_path: dict,
    raw_heading: dict,
) -> dict:
    """Detect a coherent depth trajectory erased by global camera compensation."""
    import numpy as np

    raw_depth = np.asarray([float(vector[1]) for vector in raw_vectors])
    base_depth = np.asarray([float(vector[1]) for vector in base_vectors])
    heights = np.asarray(
        [float(box.h) for box in selected_boxes[: len(raw_vectors)]],
        dtype=np.float64,
    )
    valid_heights = heights > 1e-6
    valid_raw_depth = np.abs(raw_depth) > 1e-6
    valid = valid_heights & valid_raw_depth
    consistent_direction = bool(
        np.all(valid)
        and (np.all(raw_depth > 0.0) or np.all(raw_depth < 0.0))
    )
    raw_depth_ratios = np.divide(
        np.abs(raw_depth),
        heights,
        out=np.zeros_like(raw_depth),
        where=valid_heights,
    )
    base_depth_ratios = np.divide(
        np.abs(base_depth),
        heights,
        out=np.zeros_like(base_depth),
        where=valid_heights,
    )
    base_to_raw_ratios = np.divide(
        np.abs(base_depth),
        np.abs(raw_depth),
        out=np.full_like(base_depth, MAXIMUM_BASE_TO_RAW_DEPTH_RATIO + 1.0),
        where=valid_raw_depth,
    )
    collapsed = (
        (raw_depth_ratios >= MINIMUM_RAW_DEPTH_DISPLACEMENT_BBOX_HEIGHTS)
        & (base_depth_ratios <= MAXIMUM_BASE_DEPTH_DISPLACEMENT_BBOX_HEIGHTS)
        & (base_to_raw_ratios <= MAXIMUM_BASE_TO_RAW_DEPTH_RATIO)
    )
    collapsed_fraction = float(np.mean(collapsed)) if len(collapsed) else 0.0
    heading_coherent = bool(
        raw_heading["median_residual_degrees"]
        <= MAXIMUM_DEPTH_HEADING_MEDIAN_RESIDUAL_DEGREES
        and raw_heading["maximum_residual_degrees"]
        <= MAXIMUM_DEPTH_HEADING_MAXIMUM_RESIDUAL_DEGREES
        and raw_heading["heading_range_degrees"]
        <= MAXIMUM_DEPTH_HEADING_RANGE_DEGREES
    )
    eligible = bool(
        foot_path["pca_primary_variance_fraction"]
        >= MINIMUM_DEPTH_FOOT_PATH_PRIMARY_VARIANCE_FRACTION
        and foot_path["maximum_perpendicular_residual_bbox_heights"]
        <= MAXIMUM_DEPTH_FOOT_PATH_RESIDUAL_BBOX_HEIGHTS
        and heading_coherent
        and consistent_direction
        and collapsed_fraction >= MINIMUM_DEPTH_COLLAPSE_TARGET_FRACTION
    )
    return {
        "eligible": eligible,
        "raw_depth_direction_consistent": consistent_direction,
        "raw_heading_coherent": heading_coherent,
        "collapsed_target_fraction": collapsed_fraction,
        "minimum_raw_depth_displacement_bbox_heights": float(
            np.min(raw_depth_ratios)
        ),
        "maximum_base_depth_displacement_bbox_heights": float(
            np.max(base_depth_ratios)
        ),
        "maximum_base_to_raw_depth_ratio": float(
            np.max(base_to_raw_ratios)
        ),
    }


def _point_segment_distance(
    point: tuple[float, float],
    first: tuple[float, float],
    second: tuple[float, float],
) -> float:
    import numpy as np

    point_array = np.asarray(point, dtype=np.float64)
    first_array = np.asarray(first, dtype=np.float64)
    direction = np.asarray(second, dtype=np.float64) - first_array
    length_squared = float(np.dot(direction, direction))
    if length_squared < 1e-9:
        return math.inf
    fraction = float(
        np.clip(
            np.dot(point_array - first_array, direction) / length_squared,
            0.0,
            1.0,
        )
    )
    closest = first_array + fraction * direction
    return float(np.linalg.norm(point_array - closest))


def _map_point(point: tuple[float, float], matrix) -> tuple[float, float]:
    import numpy as np

    source = np.asarray([point[0], point[1], 1.0], dtype=np.float64)
    mapped = np.asarray(matrix, dtype=np.float64) @ source
    if abs(float(mapped[2])) < 1e-9:
        raise ValueError("Corridor constraint maps a point to infinity")
    return float(mapped[0] / mapped[2]), float(mapped[1] / mapped[2])


def _detect_local_line_candidates(
    frame,
    foot: tuple[float, float],
    box_height: float,
) -> list[dict]:
    import cv2
    import numpy as np

    image = cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    ).apply(gray)
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(
        enhanced
    )[0]
    if detected is None:
        detected = np.empty((0, 1, 4), dtype=np.float32)

    minimum_length = max(12.0, box_height * 0.8)
    maximum_segment_distance = max(45.0, box_height * 3.5)
    maximum_midpoint_distance = max(100.0, box_height * 6.0)
    candidates = []
    for raw_line in detected.reshape(-1, 4):
        x1, y1, x2, y2 = [float(value) for value in raw_line]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < minimum_length:
            continue
        horizontal_fraction = abs(dx) / length
        vertical_fraction = abs(dy) / length
        if horizontal_fraction < 0.18 or vertical_fraction < 0.22:
            continue
        midpoint = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        segment_distance = _point_segment_distance(
            foot,
            (x1, y1),
            (x2, y2),
        )
        midpoint_distance = math.dist(foot, midpoint)
        if (
            segment_distance > maximum_segment_distance
            or midpoint_distance > maximum_midpoint_distance
        ):
            continue
        angle = math.degrees(math.atan2(dy, dx)) % 180.0
        weight = (
            length
            / (1.0 + segment_distance / max(1.0, box_height))
            / (1.0 + midpoint_distance / maximum_midpoint_distance)
        )
        candidates.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "angle_degrees": angle,
                "length": length,
                "segment_distance": segment_distance,
                "midpoint_distance": midpoint_distance,
                "weight": weight,
            }
        )
    return candidates


def _detect_local_line_family(
    frame,
    foot: tuple[float, float],
    box_height: float,
) -> dict:
    candidates = _detect_local_line_candidates(frame, foot, box_height)
    if not candidates:
        return {
            "candidate_count": 0,
            "family_count": 0,
            "family_weight_fraction": 0.0,
            "detected_angle_degrees": None,
        }

    bin_width = 6.0
    histogram: dict[int, float] = {}
    for candidate in candidates:
        bin_index = int(candidate["angle_degrees"] // bin_width)
        histogram[bin_index] = (
            histogram.get(bin_index, 0.0) + float(candidate["weight"])
        )
    winning_bin = max(histogram, key=histogram.get)
    winning_angle = (winning_bin + 0.5) * bin_width
    family = [
        candidate
        for candidate in candidates
        if _angle_difference_degrees(
            float(candidate["angle_degrees"]),
            winning_angle,
        )
        <= bin_width * 1.5
    ]
    doubled_x = 0.0
    doubled_y = 0.0
    for candidate in family:
        radians = math.radians(float(candidate["angle_degrees"]) * 2.0)
        weight = float(candidate["weight"])
        doubled_x += weight * math.cos(radians)
        doubled_y += weight * math.sin(radians)
    detected_angle = (
        math.degrees(math.atan2(doubled_y, doubled_x)) * 0.5
    ) % 180.0
    family_weight = float(sum(float(item["weight"]) for item in family))
    total_weight = float(sum(float(item["weight"]) for item in candidates))
    return {
        "candidate_count": len(candidates),
        "family_count": len(family),
        "family_weight_fraction": family_weight / total_weight,
        "detected_angle_degrees": detected_angle,
    }


def constrain_transforms_to_local_corridor(
    frames,
    selected_boxes,
    base_transforms,
    horizon: int,
) -> tuple[list, dict]:
    """Conditionally align one suspicious straight trajectory to local geometry."""
    import numpy as np

    target_count = len(base_transforms)
    if (
        len(frames) != len(selected_boxes)
        or len(frames) != target_count + horizon
    ):
        raise ValueError("Corridor constraint input lengths changed")

    observations = []
    raw_vectors = []
    base_vectors = []
    for index in range(target_count):
        current = selected_boxes[index]
        future = selected_boxes[index + horizon]
        base_mapped_foot = _map_point(
            future.foot,
            base_transforms[index],
        )
        raw_vector = (
            np.asarray(future.foot, dtype=np.float64)
            - np.asarray(current.foot, dtype=np.float64)
        )
        base_vector = (
            np.asarray(base_mapped_foot, dtype=np.float64)
            - np.asarray(current.foot, dtype=np.float64)
        )
        raw_vectors.append(raw_vector)
        base_vectors.append(base_vector)
        observations.append(
            {
                "target_index": index + 1,
                "current_foot": current.foot,
                "future_raw_foot": future.foot,
                "base_mapped_foot": base_mapped_foot,
            }
        )

    subject_assessment = assess_subject_trajectory(
        selected_boxes,
        horizon,
    )
    foot_path = subject_assessment["foot_path_linearity"]
    raw_heading = subject_assessment["raw_horizon_heading_fit"]
    base_heading = _heading_fit(base_vectors)
    subject_straight = subject_assessment["subject_approximately_straight"]
    depth_progress = _assess_depth_progress_collapse(
        selected_boxes,
        raw_vectors,
        base_vectors,
        foot_path,
        raw_heading,
    )
    base_suspicious = bool(
        base_heading["maximum_residual_degrees"]
        >= MINIMUM_SUSPICIOUS_BASE_HEADING_RESIDUAL_DEGREES
        and base_heading["heading_range_degrees"]
        >= MINIMUM_SUSPICIOUS_BASE_HEADING_RANGE_DEGREES
    )
    trajectory_quality = {
        "foot_path_linearity": foot_path,
        "raw_horizon_heading_fit": raw_heading,
        "base_heading_fit": base_heading,
        "subject_approximately_straight": subject_straight,
        "base_trajectory_suspicious": base_suspicious,
        "depth_progress": depth_progress,
        "thresholds": {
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
            "maximum_base_to_raw_depth_ratio": (
                MAXIMUM_BASE_TO_RAW_DEPTH_RATIO
            ),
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
        },
    }
    if depth_progress["eligible"]:
        trajectory_quality["thresholds"].update(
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

    def preserve_base(reason: str) -> tuple[list, dict]:
        return list(base_transforms), {
            "method": CORRIDOR_CONSTRAINT_METHOD,
            "applied": False,
            "decision": "preserve_base",
            "reason": reason,
            "constraint_mode": "none",
            "line_evidence_evaluated": False,
            "trajectory": trajectory_quality,
            "targets": [],
        }

    def fit_local_line_family() -> dict:
        """Fit one stable finite-segment family beside the selected pedestrian."""
        for index, observation in enumerate(observations):
            observation.update(
                _detect_local_line_family(
                    frames[index],
                    selected_boxes[index].foot,
                    selected_boxes[index].h,
                )
            )
        detected = [
            item
            for item in observations
            if item["detected_angle_degrees"] is not None
        ]
        minimum_detected = math.ceil(target_count * 0.80)
        if len(detected) < minimum_detected:
            raise ValueError(
                "Corridor constraint cannot repair the selected trajectory; "
                "local-line coverage is insufficient: "
                f"{len(detected)} < {minimum_detected}"
            )

        bin_width = 6.0
        histogram: dict[int, float] = {}
        for item in detected:
            bin_index = int(float(item["detected_angle_degrees"]) // bin_width)
            weight = max(
                0.1,
                float(item["family_weight_fraction"])
                * float(item["family_count"]),
            )
            histogram[bin_index] = histogram.get(bin_index, 0.0) + weight
        seed_bin = max(histogram, key=histogram.get)
        seed_angle = (seed_bin + 0.5) * bin_width
        coherent = [
            item
            for item in detected
            if _angle_difference_degrees(
                float(item["detected_angle_degrees"]),
                seed_angle,
            )
            <= 18.0
        ]
        minimum_coherent = math.ceil(target_count * (2.0 / 3.0))
        if len(coherent) < minimum_coherent:
            raise ValueError(
                "Corridor constraint cannot repair the selected trajectory; "
                "one coherent line family is unavailable: "
                f"{len(coherent)} < {minimum_coherent}"
            )

        fit_indices = np.asarray(
            [int(item["target_index"]) - 1 for item in coherent],
            dtype=np.float64,
        )
        fit_angles = np.asarray(
            [float(item["detected_angle_degrees"]) for item in coherent],
            dtype=np.float64,
        )
        fit_weights = np.asarray(
            [
                max(
                    0.1,
                    float(item["family_weight_fraction"])
                    * math.sqrt(float(item["family_count"])),
                )
                for item in coherent
            ],
            dtype=np.float64,
        )
        coefficients = np.polyfit(
            fit_indices,
            fit_angles,
            1,
            w=fit_weights,
        )
        residuals = np.abs(
            fit_angles - np.polyval(coefficients, fit_indices)
        )
        median_error = float(np.median(residuals))
        maximum_error = float(np.max(residuals))
        if median_error > 5.0 or maximum_error > 15.0:
            raise ValueError(
                "Corridor constraint cannot repair the selected trajectory; "
                "the local line family is not temporally stable: "
                f"median {median_error:.2f}, maximum {maximum_error:.2f}"
            )
        return {
            "coefficients": coefficients,
            "detected_target_frames": len(detected),
            "minimum_detected_target_frames": minimum_detected,
            "coherent_corridor_frames": len(coherent),
            "minimum_coherent_corridor_frames": minimum_coherent,
            "fit_median_error_degrees": median_error,
            "fit_maximum_error_degrees": maximum_error,
        }

    def fit_nearest_depth_line_family() -> dict:
        """Select the nearest coherent finite-segment family for depth motion."""
        candidates_by_frame = []
        detected_frames = 0
        seed_bins = set()
        for index in range(target_count):
            candidates = _detect_local_line_candidates(
                frames[index],
                selected_boxes[index].foot,
                selected_boxes[index].h,
            )
            normalized = []
            for candidate in candidates:
                item = dict(candidate)
                item["normalized_segment_distance_bbox_heights"] = (
                    float(item["segment_distance"])
                    / float(selected_boxes[index].h)
                )
                normalized.append(item)
                seed_bins.add(
                    int(
                        float(item["angle_degrees"])
                        // DEPTH_LINE_FAMILY_BIN_WIDTH_DEGREES
                    )
                )
            if normalized:
                detected_frames += 1
            candidates_by_frame.append(normalized)

        minimum_detected = math.ceil(target_count * 0.80)
        if detected_frames < minimum_detected:
            raise ValueError(
                "Depth-progress constraint cannot repair the selected trajectory; "
                "local finite-line coverage is insufficient: "
                f"{detected_frames} < {minimum_detected}"
            )
        minimum_coherent = math.ceil(target_count * (2.0 / 3.0))
        fitted_families = []
        for seed_bin in sorted(seed_bins):
            seed_angle = (
                seed_bin + 0.5
            ) * DEPTH_LINE_FAMILY_BIN_WIDTH_DEGREES
            selected = []
            for index, candidates in enumerate(candidates_by_frame):
                matching = [
                    candidate
                    for candidate in candidates
                    if _angle_difference_degrees(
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

            fit_indices = np.asarray(
                [index for index, _ in selected], dtype=np.float64
            )
            adjusted_angles = np.asarray(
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
            fit_weights = np.asarray(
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
            coefficients = np.polyfit(
                fit_indices,
                adjusted_angles,
                1,
                w=fit_weights,
            )
            residuals = np.abs(
                adjusted_angles - np.polyval(coefficients, fit_indices)
            )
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
            raise ValueError(
                "Depth-progress constraint cannot repair the selected trajectory; "
                "no nearest coherent finite-line family passes"
            )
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
        selected_by_frame = {
            index: candidate for index, candidate in chosen["selected"]
        }
        for index, observation in enumerate(observations):
            candidates = candidates_by_frame[index]
            selected = selected_by_frame.get(index)
            selected_angle = (
                float(selected["angle_degrees"])
                if selected is not None
                else None
            )
            family = (
                [
                    candidate
                    for candidate in candidates
                    if _angle_difference_degrees(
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
            family_weight = float(
                sum(float(item["weight"]) for item in family)
            )
            observation.update(
                {
                    "current_bbox_height": float(
                        selected_boxes[index].h
                    ),
                    "candidate_count": len(candidates),
                    "family_count": len(family),
                    "family_weight_fraction": (
                        family_weight / total_weight
                        if total_weight > 0.0
                        else 0.0
                    ),
                    "detected_angle_degrees": selected_angle,
                    "selected_family_segment_distance_px": (
                        float(selected["segment_distance"])
                        if selected is not None
                        else None
                    ),
                    "selected_family_segment_distance_bbox_heights": (
                        float(
                            selected[
                                "normalized_segment_distance_bbox_heights"
                            ]
                        )
                        if selected is not None
                        else None
                    ),
                    "line_candidates": candidates,
                }
            )
        return {
            "coefficients": chosen["coefficients"],
            "detected_target_frames": detected_frames,
            "minimum_detected_target_frames": minimum_detected,
            "coherent_corridor_frames": chosen[
                "coherent_corridor_frames"
            ],
            "minimum_coherent_corridor_frames": minimum_coherent,
            "fit_median_error_degrees": chosen[
                "fit_median_error_degrees"
            ],
            "fit_maximum_error_degrees": chosen[
                "fit_maximum_error_degrees"
            ],
            "family_selection_mode": "nearest_finite_segment_family",
            "evaluated_family_count": len(fitted_families),
            "selected_seed_angle_degrees": chosen[
                "seed_angle_degrees"
            ],
            "median_segment_distance_bbox_heights": chosen[
                "median_segment_distance_bbox_heights"
            ],
            "maximum_segment_distance_bbox_heights": chosen[
                "maximum_segment_distance_bbox_heights"
            ],
        }

    if depth_progress["eligible"]:
        line_fit = fit_nearest_depth_line_family()
        coefficients = line_fit["coefficients"]
        corrected_transforms = []
        target_evidence = []
        conflict_angles = []
        raw_heading_to_corridor_angles = []
        for index, observation in enumerate(observations):
            predicted_angle = float(np.polyval(coefficients, index)) % 180.0
            radians = math.radians(predicted_angle)
            direction = np.asarray(
                [math.cos(radians), math.sin(radians)],
                dtype=np.float64,
            )
            raw_vector = np.asarray(
                observation["future_raw_foot"], dtype=np.float64
            ) - np.asarray(observation["current_foot"], dtype=np.float64)
            if float(np.dot(direction, raw_vector)) < 0.0:
                direction *= -1.0
            current_foot = np.asarray(
                observation["current_foot"], dtype=np.float64
            )
            base_mapped_foot = np.asarray(
                observation["base_mapped_foot"], dtype=np.float64
            )
            base_vector = base_mapped_foot - current_foot
            progress = float(np.linalg.norm(base_vector))
            if progress <= 1e-6:
                raise ValueError(
                    f"Depth-progress target {index + 1} has zero future progress"
                )
            constrained_foot = current_foot + direction * progress
            correction = constrained_foot - base_mapped_foot
            correction_magnitude = float(np.linalg.norm(correction))
            maximum_correction = max(24.0, selected_boxes[index].h * 1.25)
            if correction_magnitude > maximum_correction:
                raise ValueError(
                    "Depth-progress constraint correction exceeds its scoped bound; "
                    f"target {index + 1} correction "
                    f"{correction_magnitude:.2f} > {maximum_correction:.2f}"
                )
            if float(direction[1] * raw_vector[1]) <= 0.0:
                raise ValueError(
                    "Depth-progress constraint reversed the raw depth direction"
                )
            raw_predicted_angle = (
                float(raw_heading["fit_intercept_degrees"])
                + float(raw_heading["fit_slope_degrees_per_frame"]) * index
            ) % 180.0
            raw_direction = np.asarray(
                [
                    math.cos(math.radians(raw_predicted_angle)),
                    math.sin(math.radians(raw_predicted_angle)),
                ],
                dtype=np.float64,
            )
            if float(np.dot(raw_direction, raw_vector)) < 0.0:
                raw_direction *= -1.0
            raw_heading_to_corridor_angle = (
                _directed_vector_difference_degrees(raw_direction, direction)
            )
            raw_heading_to_corridor_angles.append(
                raw_heading_to_corridor_angle
            )

            translation = np.eye(3, dtype=np.float64)
            translation[0, 2] = float(correction[0])
            translation[1, 2] = float(correction[1])
            corrected = translation @ np.asarray(
                base_transforms[index], dtype=np.float64
            )
            corrected /= corrected[2, 2]
            verified_foot = _map_point(
                observation["future_raw_foot"], corrected
            )
            if not np.allclose(
                verified_foot, constrained_foot, rtol=0.0, atol=1e-9
            ):
                raise ValueError("Depth-progress full-layer translation changed")

            conflict_angle = _directed_vector_difference_degrees(
                base_vector, direction
            )
            conflict_angles.append(conflict_angle)
            target_evidence.append(
                {
                    **observation,
                    "constraint_mode": "depth_progress",
                    "direction_source": "stable_local_line_family",
                    "raw_heading_predicted_angle_degrees": (
                        raw_predicted_angle
                    ),
                    "raw_heading_to_corridor_angle_degrees": (
                        raw_heading_to_corridor_angle
                    ),
                    "predicted_corridor_angle_degrees": predicted_angle,
                    "oriented_corridor_direction": direction.tolist(),
                    "base_trajectory_angle_degrees": math.degrees(
                        math.atan2(base_vector[1], base_vector[0])
                    )
                    % 360.0,
                    "base_corridor_angular_error_degrees": conflict_angle,
                    "preserved_progress_px": progress,
                    "constrained_foot": constrained_foot.tolist(),
                    "full_layer_translation_correction": correction.tolist(),
                    "full_layer_translation_correction_magnitude_px": (
                        correction_magnitude
                    ),
                    "maximum_correction_px": maximum_correction,
                    "corrected_future_to_current_homography": corrected.tolist(),
                }
            )
            corrected_transforms.append(corrected)

        return corrected_transforms, {
            "method": CORRIDOR_CONSTRAINT_METHOD,
            "applied": True,
            "decision": "apply_depth_progress",
            "reason": (
                "camera_compensation_collapsed_consistent_raw_depth_progress"
            ),
            "constraint_mode": "depth_progress",
            "line_evidence_evaluated": True,
            "trajectory": trajectory_quality,
            "fit_slope_degrees_per_frame": float(
                coefficients[0]
            ),
            "fit_intercept_degrees": float(
                coefficients[1]
            ),
            "detected_target_frames": line_fit["detected_target_frames"],
            "minimum_detected_target_frames": line_fit[
                "minimum_detected_target_frames"
            ],
            "coherent_corridor_frames": line_fit[
                "coherent_corridor_frames"
            ],
            "minimum_coherent_corridor_frames": line_fit[
                "minimum_coherent_corridor_frames"
            ],
            "fit_median_error_degrees": line_fit[
                "fit_median_error_degrees"
            ],
            "fit_maximum_error_degrees": line_fit[
                "fit_maximum_error_degrees"
            ],
            "family_selection_mode": line_fit[
                "family_selection_mode"
            ],
            "evaluated_family_count": line_fit[
                "evaluated_family_count"
            ],
            "selected_seed_angle_degrees": line_fit[
                "selected_seed_angle_degrees"
            ],
            "median_segment_distance_bbox_heights": line_fit[
                "median_segment_distance_bbox_heights"
            ],
            "maximum_segment_distance_bbox_heights": line_fit[
                "maximum_segment_distance_bbox_heights"
            ],
            "raw_heading_to_corridor_degrees": {
                "minimum": float(np.min(raw_heading_to_corridor_angles)),
                "median": float(np.median(raw_heading_to_corridor_angles)),
                "maximum": float(np.max(raw_heading_to_corridor_angles)),
            },
            "base_corridor_conflict_degrees": {
                "minimum": float(np.min(conflict_angles)),
                "median": float(np.median(conflict_angles)),
                "maximum": float(np.max(conflict_angles)),
            },
            "targets": target_evidence,
        }

    if not subject_straight:
        return preserve_base("subject_trajectory_not_approximately_straight")
    if not base_suspicious:
        return preserve_base("base_trajectory_not_suspicious")

    line_fit = fit_local_line_family()
    coefficients = line_fit["coefficients"]

    corrected_transforms = []
    target_evidence = []
    conflict_angles = []
    for index, observation in enumerate(observations):
        predicted_angle = float(np.polyval(coefficients, index)) % 180.0
        radians = math.radians(predicted_angle)
        corridor = np.asarray(
            [math.cos(radians), math.sin(radians)],
            dtype=np.float64,
        )
        raw_vector = np.asarray(observation["future_raw_foot"]) - np.asarray(
            observation["current_foot"]
        )
        if float(np.dot(corridor, raw_vector)) < 0:
            corridor *= -1.0

        current_foot = np.asarray(
            observation["current_foot"],
            dtype=np.float64,
        )
        base_mapped_foot = np.asarray(
            observation["base_mapped_foot"],
            dtype=np.float64,
        )
        base_vector = base_mapped_foot - current_foot
        progress = float(np.linalg.norm(base_vector))
        if progress <= 1e-6:
            raise ValueError(
                f"Corridor target {index + 1} has zero future progress"
            )
        constrained_foot = current_foot + corridor * progress
        correction = constrained_foot - base_mapped_foot
        correction_magnitude = float(np.linalg.norm(correction))
        maximum_correction = max(24.0, selected_boxes[index].h * 1.25)
        conflict_angle = _directed_vector_difference_degrees(
            base_vector,
            corridor,
        )
        conflict_angles.append(conflict_angle)
        if conflict_angle < MINIMUM_SUSTAINED_CORRIDOR_CONFLICT_DEGREES:
            raise ValueError(
                "Corridor constraint cannot repair a suspicious straight trajectory; "
                f"target {index + 1} conflict {conflict_angle:.2f}° < "
                f"{MINIMUM_SUSTAINED_CORRIDOR_CONFLICT_DEGREES:.2f}°"
            )
        if correction_magnitude > maximum_correction:
            raise ValueError(
                "Corridor constraint cannot repair a suspicious straight trajectory; "
                f"target {index + 1} correction "
                f"{correction_magnitude:.2f} > {maximum_correction:.2f}"
            )

        translation = np.eye(3, dtype=np.float64)
        translation[0, 2] = float(correction[0])
        translation[1, 2] = float(correction[1])
        corrected = translation @ np.asarray(
            base_transforms[index],
            dtype=np.float64,
        )
        corrected /= corrected[2, 2]
        verified_foot = _map_point(
            observation["future_raw_foot"],
            corrected,
        )
        if not np.allclose(
            verified_foot,
            constrained_foot,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError("Corridor full-layer translation changed")

        base_angle = math.degrees(
            math.atan2(base_vector[1], base_vector[0])
        ) % 360.0
        target_evidence.append(
            {
                **observation,
                "predicted_corridor_angle_degrees": predicted_angle,
                "oriented_corridor_direction": corridor.tolist(),
                "base_trajectory_angle_degrees": base_angle,
                "base_corridor_angular_error_degrees": conflict_angle,
                "preserved_progress_px": progress,
                "constrained_foot": constrained_foot.tolist(),
                "full_layer_translation_correction": correction.tolist(),
                "full_layer_translation_correction_magnitude_px": (
                    correction_magnitude
                ),
                "maximum_correction_px": maximum_correction,
                "corrected_future_to_current_homography": corrected.tolist(),
            }
        )
        corrected_transforms.append(corrected)

    return corrected_transforms, {
        "method": CORRIDOR_CONSTRAINT_METHOD,
        "applied": True,
        "decision": "apply_corridor",
        "reason": "straight_subject_with_suspicious_base_and_stable_corridor",
        "constraint_mode": "local_line",
        "line_evidence_evaluated": True,
        "trajectory": trajectory_quality,
        "detected_target_frames": line_fit["detected_target_frames"],
        "minimum_detected_target_frames": line_fit[
            "minimum_detected_target_frames"
        ],
        "coherent_corridor_frames": line_fit["coherent_corridor_frames"],
        "minimum_coherent_corridor_frames": line_fit[
            "minimum_coherent_corridor_frames"
        ],
        "fit_slope_degrees_per_frame": float(coefficients[0]),
        "fit_intercept_degrees": float(coefficients[1]),
        "fit_median_error_degrees": line_fit[
            "fit_median_error_degrees"
        ],
        "fit_maximum_error_degrees": line_fit[
            "fit_maximum_error_degrees"
        ],
        "base_corridor_conflict_degrees": {
            "minimum": float(np.min(conflict_angles)),
            "median": float(np.median(conflict_angles)),
            "maximum": float(np.max(conflict_angles)),
        },
        "targets": target_evidence,
    }
