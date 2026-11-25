"""Shared, conservative frame preprocessing for Task 135 audit and generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    ALIGNMENT_GLOBAL_MAX_PX,
    ALIGNMENT_LOCAL_MEDIAN_MAX_PX,
    ALIGNMENT_LOCAL_P95_MAX_PX,
    ALIGNMENT_MIN_TEXTURED_CELLS,
    ALIGNMENT_REQUIRED_QUADRANTS,
    REGISTRATION_OUTPUT_CENTRAL_FRACTION,
)
from .measurement import AlignmentMeasurement, measure_alignment
from .registration import (
    RegistrationResult,
    common_output_crop,
    homography_safety_violations,
    register_homography,
    register_similarity,
    register_translation,
    similarity_safety_violations,
    translation_safety_violations,
)


@dataclass(frozen=True)
class PreprocessedPair:
    input_bgr: np.ndarray
    target_bgr: np.ndarray
    method: str
    output_alignment: AlignmentMeasurement
    identity_alignment: AlignmentMeasurement
    attempted_registration: RegistrationResult | None
    registered_alignment: AlignmentMeasurement | None
    registration_error: str | None
    safety_violations: tuple[str, ...]


def alignment_passes(measurement: AlignmentMeasurement) -> bool:
    """Return whether one measured frame satisfies every spatial boundary."""

    return (
        measurement.global_displacement_px <= ALIGNMENT_GLOBAL_MAX_PX
        and measurement.local_median_displacement_px is not None
        and measurement.local_median_displacement_px
        <= ALIGNMENT_LOCAL_MEDIAN_MAX_PX
        and measurement.local_p95_displacement_px is not None
        and measurement.local_p95_displacement_px <= ALIGNMENT_LOCAL_P95_MAX_PX
        and measurement.textured_cell_count >= ALIGNMENT_MIN_TEXTURED_CELLS
        and measurement.textured_quadrant_count >= ALIGNMENT_REQUIRED_QUADRANTS
    )


def preprocess_pair(
    input_bgr: np.ndarray,
    target_bgr: np.ndarray,
    *,
    output_crop_fraction: float = REGISTRATION_OUTPUT_CENTRAL_FRACTION,
    allow_similarity: bool = False,
    allow_translation: bool = False,
) -> PreprocessedPair:
    """Keep passing identity; otherwise accept only a safe planned registration."""

    cropped_input = common_output_crop(input_bgr, output_crop_fraction)
    cropped_identity_target = common_output_crop(
        target_bgr, output_crop_fraction
    )
    identity_alignment = measure_alignment(cropped_input, cropped_identity_target)
    if alignment_passes(identity_alignment):
        return PreprocessedPair(
            input_bgr=cropped_input,
            target_bgr=cropped_identity_target,
            method="identity",
            output_alignment=identity_alignment,
            identity_alignment=identity_alignment,
            attempted_registration=None,
            registered_alignment=None,
            registration_error=None,
            safety_violations=(),
        )

    registration: RegistrationResult | None = None
    registered_alignment: AlignmentMeasurement | None = None
    violations: tuple[str, ...] = ()
    errors: list[str] = []
    try:
        registration = register_homography(input_bgr, target_bgr)
        violations = homography_safety_violations(
            registration,
            width=input_bgr.shape[1],
            height=input_bgr.shape[0],
            output_crop_fraction=output_crop_fraction,
        )
        registered_target = common_output_crop(
            registration.registered_target_bgr, output_crop_fraction
        )
        registered_alignment = measure_alignment(cropped_input, registered_target)
        if not violations and alignment_passes(registered_alignment):
            return PreprocessedPair(
                input_bgr=cropped_input,
                target_bgr=registered_target,
                method="homography",
                output_alignment=registered_alignment,
                identity_alignment=identity_alignment,
                attempted_registration=registration,
                registered_alignment=registered_alignment,
                registration_error=None,
                safety_violations=(),
            )
    except ValueError as error:
        errors.append(f"homography: {error}")

    if allow_similarity:
        try:
            registration = register_similarity(input_bgr, target_bgr)
            violations = similarity_safety_violations(
                registration,
                width=input_bgr.shape[1],
                height=input_bgr.shape[0],
                output_crop_fraction=output_crop_fraction,
            )
            registered_target = common_output_crop(
                registration.registered_target_bgr, output_crop_fraction
            )
            registered_alignment = measure_alignment(
                cropped_input, registered_target
            )
            if not violations and alignment_passes(registered_alignment):
                return PreprocessedPair(
                    input_bgr=cropped_input,
                    target_bgr=registered_target,
                    method="similarity",
                    output_alignment=registered_alignment,
                    identity_alignment=identity_alignment,
                    attempted_registration=registration,
                    registered_alignment=registered_alignment,
                    registration_error=None,
                    safety_violations=(),
                )
        except ValueError as error:
            errors.append(f"similarity: {error}")

    if allow_translation:
        try:
            registration = register_translation(input_bgr, target_bgr)
            violations = translation_safety_violations(
                registration,
                width=input_bgr.shape[1],
                height=input_bgr.shape[0],
                output_crop_fraction=output_crop_fraction,
            )
            registered_target = common_output_crop(
                registration.registered_target_bgr, output_crop_fraction
            )
            registered_alignment = measure_alignment(
                cropped_input, registered_target
            )
            if not violations and alignment_passes(registered_alignment):
                return PreprocessedPair(
                    input_bgr=cropped_input,
                    target_bgr=registered_target,
                    method="translation",
                    output_alignment=registered_alignment,
                    identity_alignment=identity_alignment,
                    attempted_registration=registration,
                    registered_alignment=registered_alignment,
                    registration_error=None,
                    safety_violations=(),
                )
        except ValueError as error:
            errors.append(f"translation: {error}")

    return PreprocessedPair(
        input_bgr=cropped_input,
        target_bgr=cropped_identity_target,
        method="identity",
        output_alignment=identity_alignment,
        identity_alignment=identity_alignment,
        attempted_registration=registration,
        registered_alignment=registered_alignment,
        registration_error="; ".join(errors) or None,
        safety_violations=violations,
    )
