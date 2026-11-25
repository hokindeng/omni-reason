"""Deterministic, safety-bounded Target registration for Task 135.

The functions in this module map a publisher normal-light Target frame into the
coordinate system of its low-light Input partner. Only the homography path is
accepted by ``preprocessing.py``. Translation and dense-flow helpers remain solely
to reproduce the dated calibration reports; they are not output strategies.
Eligibility remains fail-closed and is decided from the resulting media by the
shared quality engine.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import (
    REGISTRATION_ANALYSIS_MAX_DIMENSION,
    REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS,
    REGISTRATION_FEATURE_COUNT,
    REGISTRATION_FEATURE_RATIO_MAX,
    REGISTRATION_HOMOGRAPHY_REPROJECTION_MAX_PX,
    REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION,
    REGISTRATION_MAX_P95_DIAGONAL_FRACTION,
    REGISTRATION_MIN_CROPPED_VALID_FRACTION,
    REGISTRATION_MIN_FEATURE_MATCHES,
    REGISTRATION_MIN_HOMOGRAPHY_INLIER_FRACTION,
    REGISTRATION_MIN_HOMOGRAPHY_INLIERS,
    REGISTRATION_OUTPUT_CENTRAL_FRACTION,
    REGISTRATION_SIMILARITY_ROTATION_MAX_DEGREES,
    REGISTRATION_SIMILARITY_SCALE_MAX,
    REGISTRATION_SIMILARITY_SCALE_MIN,
    REGISTRATION_TRANSLATION_PHASE_RESPONSE_MIN,
)


@dataclass(frozen=True)
class RegistrationResult:
    method: str
    registered_target_bgr: np.ndarray
    valid_mask: np.ndarray
    displacement_median_px: float
    displacement_p95_px: float
    displacement_max_px: float
    fold_fraction: float
    feature_match_count: int | None = None
    homography_inlier_count: int | None = None
    homography_inlier_fraction: float | None = None
    phase_response: float | None = None
    target_to_input_matrix: tuple[tuple[float, ...], ...] | None = None


def _validate_pair(
    input_bgr: np.ndarray, target_bgr: np.ndarray
) -> tuple[int, int]:
    for role, frame in (("input", input_bgr), ("target", target_bgr)):
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or min(frame.shape[:2]) < 32
        ):
            raise ValueError(f"{role} must be an HxWx3 uint8 BGR image")
    if input_bgr.shape != target_bgr.shape:
        raise ValueError("input and target geometry differ")
    return input_bgr.shape[1], input_bgr.shape[0]


def _analysis_luma(frame: np.ndarray) -> tuple[np.ndarray, float]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, REGISTRATION_ANALYSIS_MAX_DIMENSION / max(gray.shape))
    if scale < 1.0:
        size = (
            max(32, int(round(gray.shape[1] * scale))),
            max(32, int(round(gray.shape[0] * scale))),
        )
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    return cv2.GaussianBlur(gray, (5, 5), 0), scale


@functools.lru_cache(maxsize=16)
def _hanning(width: int, height: int) -> np.ndarray:
    return cv2.createHanningWindow((width, height), cv2.CV_32F)


def _warp_valid_mask_affine(
    width: int, height: int, matrix: np.ndarray
) -> np.ndarray:
    source = np.full((height, width), 255, dtype=np.uint8)
    return cv2.warpAffine(
        source,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _warp_valid_mask_perspective(
    width: int, height: int, matrix: np.ndarray
) -> np.ndarray:
    source = np.full((height, width), 255, dtype=np.uint8)
    return cv2.warpPerspective(
        source,
        matrix,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _grid_displacements(
    width: int, height: int, matrix: np.ndarray
) -> np.ndarray:
    xs = np.linspace(0.0, width - 1.0, num=33, dtype=np.float64)
    ys = np.linspace(0.0, height - 1.0, num=19, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.stack((grid_x.ravel(), grid_y.ravel()), axis=1)
    homogeneous = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    mapped = (matrix @ homogeneous.T).T
    mapped = mapped[:, :2] / mapped[:, 2:3]
    return np.linalg.norm(mapped - points, axis=1)


def _displacement_summary(values: np.ndarray) -> tuple[float, float, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("registration produced no finite displacement")
    return (
        float(np.median(finite)),
        float(np.percentile(finite, 95)),
        float(np.max(finite)),
    )


def register_translation(
    input_bgr: np.ndarray, target_bgr: np.ndarray
) -> RegistrationResult:
    """Register Target with one illumination-normalized global translation."""

    width, height = _validate_pair(input_bgr, target_bgr)
    input_gray, input_scale = _analysis_luma(input_bgr)
    target_gray, target_scale = _analysis_luma(target_bgr)
    if input_scale != target_scale or input_gray.shape != target_gray.shape:
        raise AssertionError("equal source geometry produced unequal analysis geometry")
    float_input = input_gray.astype(np.float32)
    float_target = target_gray.astype(np.float32)
    shift, response = cv2.phaseCorrelate(
        float_input,
        float_target,
        _hanning(input_gray.shape[1], input_gray.shape[0]),
    )
    # phaseCorrelate(input, target) reports the Input-to-Target translation.  Target therefore
    # moves by the negative shift to land in Input coordinates.
    shift_x = -float(shift[0]) / input_scale
    shift_y = -float(shift[1]) / input_scale
    matrix = np.asarray(((1.0, 0.0, shift_x), (0.0, 1.0, shift_y)), dtype=np.float64)
    registered = cv2.warpAffine(
        target_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    valid_mask = _warp_valid_mask_affine(width, height, matrix)
    displacement = math.hypot(shift_x, shift_y)
    return RegistrationResult(
        method="translation",
        registered_target_bgr=np.ascontiguousarray(registered),
        valid_mask=np.ascontiguousarray(valid_mask),
        displacement_median_px=displacement,
        displacement_p95_px=displacement,
        displacement_max_px=displacement,
        fold_fraction=0.0,
        phase_response=float(response),
        target_to_input_matrix=tuple(
            tuple(float(value) for value in row) for row in matrix
        ),
    )


def _scale_homography_to_source(matrix: np.ndarray, scale: float) -> np.ndarray:
    analysis_scale = np.asarray(
        ((scale, 0.0, 0.0), (0.0, scale, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    return np.linalg.inv(analysis_scale) @ matrix @ analysis_scale


def register_homography(
    input_bgr: np.ndarray, target_bgr: np.ndarray
) -> RegistrationResult:
    """Register Target to Input with deterministic SIFT matches and a robust homography."""

    width, height = _validate_pair(input_bgr, target_bgr)
    input_gray, input_scale = _analysis_luma(input_bgr)
    target_gray, target_scale = _analysis_luma(target_bgr)
    if input_scale != target_scale or input_gray.shape != target_gray.shape:
        raise AssertionError("equal source geometry produced unequal analysis geometry")
    detector = cv2.SIFT_create(
        nfeatures=REGISTRATION_FEATURE_COUNT,
        contrastThreshold=0.01,
        edgeThreshold=15,
    )
    input_points, input_descriptors = detector.detectAndCompute(input_gray, None)
    target_points, target_descriptors = detector.detectAndCompute(target_gray, None)
    if input_descriptors is None or target_descriptors is None:
        raise ValueError("homography registration found no feature descriptors")
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        target_descriptors, input_descriptors, k=2
    )
    accepted = [
        first
        for first, second in matches
        if first.distance < REGISTRATION_FEATURE_RATIO_MAX * second.distance
    ]
    if len(accepted) < REGISTRATION_MIN_FEATURE_MATCHES:
        raise ValueError(
            "homography registration has insufficient feature matches: "
            f"{len(accepted)}"
        )
    target_xy = np.float32(
        [target_points[item.queryIdx].pt for item in accepted]
    ).reshape(-1, 1, 2)
    input_xy = np.float32(
        [input_points[item.trainIdx].pt for item in accepted]
    ).reshape(-1, 1, 2)
    cv2.setRNGSeed(135)
    analysis_matrix, inlier_mask = cv2.findHomography(
        target_xy,
        input_xy,
        cv2.USAC_MAGSAC,
        REGISTRATION_HOMOGRAPHY_REPROJECTION_MAX_PX,
        maxIters=10_000,
        confidence=0.999,
    )
    if analysis_matrix is None or inlier_mask is None:
        raise ValueError("homography registration could not estimate a transform")
    inliers = int(np.count_nonzero(inlier_mask))
    if inliers < REGISTRATION_MIN_HOMOGRAPHY_INLIERS:
        raise ValueError(
            "homography registration has insufficient inliers: " f"{inliers}"
        )
    source_matrix = _scale_homography_to_source(analysis_matrix, input_scale)
    if not np.all(np.isfinite(source_matrix)) or abs(source_matrix[2, 2]) < 1e-12:
        raise ValueError("homography registration produced a non-finite matrix")
    source_matrix /= source_matrix[2, 2]
    registered = cv2.warpPerspective(
        target_bgr,
        source_matrix,
        (width, height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    valid_mask = _warp_valid_mask_perspective(width, height, source_matrix)
    median, p95, maximum = _displacement_summary(
        _grid_displacements(width, height, source_matrix)
    )
    return RegistrationResult(
        method="homography",
        registered_target_bgr=np.ascontiguousarray(registered),
        valid_mask=np.ascontiguousarray(valid_mask),
        displacement_median_px=median,
        displacement_p95_px=p95,
        displacement_max_px=maximum,
        fold_fraction=0.0 if np.linalg.det(source_matrix[:2, :2]) > 0.0 else 1.0,
        feature_match_count=len(accepted),
        homography_inlier_count=inliers,
        homography_inlier_fraction=inliers / len(accepted),
        target_to_input_matrix=tuple(
            tuple(float(value) for value in row) for row in source_matrix
        ),
    )


def register_similarity(
    input_bgr: np.ndarray, target_bgr: np.ndarray
) -> RegistrationResult:
    """Register Target with a deterministic rotation/translation/uniform-scale fit."""

    width, height = _validate_pair(input_bgr, target_bgr)
    input_gray, input_scale = _analysis_luma(input_bgr)
    target_gray, target_scale = _analysis_luma(target_bgr)
    if input_scale != target_scale or input_gray.shape != target_gray.shape:
        raise AssertionError("equal source geometry produced unequal analysis geometry")
    detector = cv2.SIFT_create(
        nfeatures=REGISTRATION_FEATURE_COUNT,
        contrastThreshold=0.01,
        edgeThreshold=15,
    )
    input_points, input_descriptors = detector.detectAndCompute(input_gray, None)
    target_points, target_descriptors = detector.detectAndCompute(target_gray, None)
    if input_descriptors is None or target_descriptors is None:
        raise ValueError("similarity registration found no feature descriptors")
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        target_descriptors, input_descriptors, k=2
    )
    accepted = [
        first
        for first, second in matches
        if first.distance < REGISTRATION_FEATURE_RATIO_MAX * second.distance
    ]
    if len(accepted) < REGISTRATION_MIN_FEATURE_MATCHES:
        raise ValueError(
            "similarity registration has insufficient feature matches: "
            f"{len(accepted)}"
        )
    target_xy = np.float32(
        [target_points[item.queryIdx].pt for item in accepted]
    ).reshape(-1, 1, 2)
    input_xy = np.float32(
        [input_points[item.trainIdx].pt for item in accepted]
    ).reshape(-1, 1, 2)
    cv2.setRNGSeed(135)
    analysis_affine, inlier_mask = cv2.estimateAffinePartial2D(
        target_xy,
        input_xy,
        method=cv2.RANSAC,
        ransacReprojThreshold=REGISTRATION_HOMOGRAPHY_REPROJECTION_MAX_PX,
        maxIters=10_000,
        confidence=0.999,
        refineIters=10,
    )
    if analysis_affine is None or inlier_mask is None:
        raise ValueError("similarity registration could not estimate a transform")
    inliers = int(np.count_nonzero(inlier_mask))
    if inliers < REGISTRATION_MIN_HOMOGRAPHY_INLIERS:
        raise ValueError(
            "similarity registration has insufficient inliers: " f"{inliers}"
        )
    analysis_homography = np.vstack(
        (analysis_affine.astype(np.float64), np.asarray((0.0, 0.0, 1.0)))
    )
    source_homography = _scale_homography_to_source(
        analysis_homography, input_scale
    )
    source_affine = source_homography[:2, :]
    if (
        not np.all(np.isfinite(source_affine))
        or np.linalg.det(source_affine[:, :2]) <= 0.0
    ):
        raise ValueError("similarity registration produced an invalid matrix")
    registered = cv2.warpAffine(
        target_bgr,
        source_affine,
        (width, height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    valid_mask = _warp_valid_mask_affine(width, height, source_affine)
    median, p95, maximum = _displacement_summary(
        _grid_displacements(width, height, source_homography)
    )
    return RegistrationResult(
        method="similarity",
        registered_target_bgr=np.ascontiguousarray(registered),
        valid_mask=np.ascontiguousarray(valid_mask),
        displacement_median_px=median,
        displacement_p95_px=p95,
        displacement_max_px=maximum,
        fold_fraction=0.0,
        feature_match_count=len(accepted),
        homography_inlier_count=inliers,
        homography_inlier_fraction=inliers / len(accepted),
        target_to_input_matrix=tuple(
            tuple(float(value) for value in row) for row in source_homography
        ),
    )


def _resize_flow_to_source(
    flow: np.ndarray, *, width: int, height: int, scale: float
) -> np.ndarray:
    if scale == 1.0:
        return flow.astype(np.float32, copy=False)
    resized = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
    resized[..., 0] /= scale
    resized[..., 1] /= scale
    return resized.astype(np.float32, copy=False)


def _flow_fold_fraction(flow: np.ndarray) -> float:
    map_x = np.arange(flow.shape[1], dtype=np.float32)[None, :] + flow[..., 0]
    map_y = np.arange(flow.shape[0], dtype=np.float32)[:, None] + flow[..., 1]
    dx_x = np.gradient(map_x, axis=1)
    dx_y = np.gradient(map_x, axis=0)
    dy_x = np.gradient(map_y, axis=1)
    dy_y = np.gradient(map_y, axis=0)
    determinant = dx_x * dy_y - dx_y * dy_x
    return float(np.mean(determinant <= 0.0))


def _mapping_fold_fraction(map_x: np.ndarray, map_y: np.ndarray) -> float:
    dx_x = np.gradient(map_x, axis=1)
    dx_y = np.gradient(map_x, axis=0)
    dy_x = np.gradient(map_y, axis=1)
    dy_y = np.gradient(map_y, axis=0)
    determinant = dx_x * dy_y - dx_y * dy_x
    return float(np.mean(determinant <= 0.0))


def register_homography_dense_flow(
    input_bgr: np.ndarray, target_bgr: np.ndarray
) -> RegistrationResult:
    """Compose robust homography with a residual DIS field and resample Target once."""

    width, height = _validate_pair(input_bgr, target_bgr)
    homography = register_homography(input_bgr, target_bgr)
    if homography.target_to_input_matrix is None:
        raise AssertionError("homography registration did not return its matrix")
    input_gray, input_scale = _analysis_luma(input_bgr)
    target_gray, target_scale = _analysis_luma(
        homography.registered_target_bgr
    )
    if input_scale != target_scale or input_gray.shape != target_gray.shape:
        raise AssertionError("equal source geometry produced unequal analysis geometry")
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    estimator.setUseSpatialPropagation(True)
    analysis_flow = estimator.calc(input_gray, target_gray, None)
    residual_flow = _resize_flow_to_source(
        analysis_flow,
        width=width,
        height=height,
        scale=input_scale,
    )
    grid_x = np.broadcast_to(
        np.arange(width, dtype=np.float32)[None, :], (height, width)
    )
    grid_y = np.broadcast_to(
        np.arange(height, dtype=np.float32)[:, None], (height, width)
    )
    intermediate_x = grid_x + residual_flow[..., 0]
    intermediate_y = grid_y + residual_flow[..., 1]
    input_to_target = np.linalg.inv(
        np.asarray(homography.target_to_input_matrix, dtype=np.float64)
    )
    denominator = (
        input_to_target[2, 0] * intermediate_x
        + input_to_target[2, 1] * intermediate_y
        + input_to_target[2, 2]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        map_x = (
            input_to_target[0, 0] * intermediate_x
            + input_to_target[0, 1] * intermediate_y
            + input_to_target[0, 2]
        ) / denominator
        map_y = (
            input_to_target[1, 0] * intermediate_x
            + input_to_target[1, 1] * intermediate_y
            + input_to_target[1, 2]
        ) / denominator
    map_x = map_x.astype(np.float32)
    map_y = map_y.astype(np.float32)
    finite = np.isfinite(map_x) & np.isfinite(map_y)
    safe_x = np.where(finite, map_x, -1.0).astype(np.float32)
    safe_y = np.where(finite, map_y, -1.0).astype(np.float32)
    registered = cv2.remap(
        target_bgr,
        safe_x,
        safe_y,
        interpolation=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    valid = (
        finite
        & (map_x >= 0.0)
        & (map_x <= width - 1.0)
        & (map_y >= 0.0)
        & (map_y <= height - 1.0)
    )
    displacement = np.sqrt((map_x - grid_x) ** 2 + (map_y - grid_y) ** 2)
    median, p95, maximum = _displacement_summary(displacement[finite])
    return RegistrationResult(
        method="homography+dense-flow",
        registered_target_bgr=np.ascontiguousarray(registered),
        valid_mask=np.ascontiguousarray(valid.astype(np.uint8) * 255),
        displacement_median_px=median,
        displacement_p95_px=p95,
        displacement_max_px=maximum,
        fold_fraction=_mapping_fold_fraction(safe_x, safe_y),
        feature_match_count=homography.feature_match_count,
        homography_inlier_count=homography.homography_inlier_count,
        homography_inlier_fraction=homography.homography_inlier_fraction,
    )


def register_dense_flow(
    input_bgr: np.ndarray, target_bgr: np.ndarray
) -> RegistrationResult:
    """Register Target by sampling it with deterministic Input-to-Target DIS flow."""

    width, height = _validate_pair(input_bgr, target_bgr)
    input_gray, input_scale = _analysis_luma(input_bgr)
    target_gray, target_scale = _analysis_luma(target_bgr)
    if input_scale != target_scale or input_gray.shape != target_gray.shape:
        raise AssertionError("equal source geometry produced unequal analysis geometry")
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    estimator.setUseSpatialPropagation(True)
    analysis_flow = estimator.calc(input_gray, target_gray, None)
    flow = _resize_flow_to_source(
        analysis_flow,
        width=width,
        height=height,
        scale=input_scale,
    )
    grid_x = np.arange(width, dtype=np.float32)[None, :] + flow[..., 0]
    grid_y = np.arange(height, dtype=np.float32)[:, None] + flow[..., 1]
    registered = cv2.remap(
        target_bgr,
        grid_x,
        grid_y,
        interpolation=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    valid_mask = (
        (grid_x >= 0.0)
        & (grid_x <= width - 1.0)
        & (grid_y >= 0.0)
        & (grid_y <= height - 1.0)
    ).astype(np.uint8) * 255
    magnitude = np.linalg.norm(flow, axis=2)
    median, p95, maximum = _displacement_summary(magnitude)
    return RegistrationResult(
        method="dense-flow",
        registered_target_bgr=np.ascontiguousarray(registered),
        valid_mask=np.ascontiguousarray(valid_mask),
        displacement_median_px=median,
        displacement_p95_px=p95,
        displacement_max_px=maximum,
        fold_fraction=_flow_fold_fraction(flow),
    )


def common_output_crop(
    frame: np.ndarray,
    fraction: float = REGISTRATION_OUTPUT_CENTRAL_FRACTION,
) -> np.ndarray:
    """Return the fixed even-sized central crop applied identically to both roles."""

    if not isinstance(frame, np.ndarray) or frame.ndim not in {2, 3}:
        raise ValueError("output crop requires a 2D or 3D array")
    if fraction not in REGISTRATION_ALLOWED_OUTPUT_CENTRAL_FRACTIONS:
        raise ValueError("unsupported output crop fraction")
    height, width = frame.shape[:2]
    crop_height = int(math.floor(height * fraction))
    crop_width = int(math.floor(width * fraction))
    crop_height -= crop_height % 2
    crop_width -= crop_width % 2
    if crop_height < 8 or crop_width < 8:
        raise ValueError("output crop would be too small")
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return np.ascontiguousarray(
        frame[top : top + crop_height, left : left + crop_width]
    )


def _registration_safety_violations(
    result: RegistrationResult,
    *,
    width: int,
    height: int,
    output_crop_fraction: float = REGISTRATION_OUTPUT_CENTRAL_FRACTION,
) -> tuple[str, ...]:
    if width < 1 or height < 1:
        raise ValueError("source geometry must be positive")
    diagonal = math.hypot(width, height)
    reasons: list[str] = []
    if result.fold_fraction != 0.0:
        reasons.append("orientation_reversal")
    if (
        result.homography_inlier_fraction is None
        or result.homography_inlier_fraction
        < REGISTRATION_MIN_HOMOGRAPHY_INLIER_FRACTION
    ):
        reasons.append("insufficient_inlier_fraction")
    valid_fraction = float(
        np.mean(
            common_output_crop(result.valid_mask, output_crop_fraction) == 255
        )
    )
    if valid_fraction < REGISTRATION_MIN_CROPPED_VALID_FRACTION:
        reasons.append("incomplete_cropped_support")
    if (
        result.displacement_p95_px
        > diagonal * REGISTRATION_MAX_P95_DIAGONAL_FRACTION
    ):
        reasons.append("p95_displacement_too_large")
    if (
        result.displacement_max_px
        > diagonal * REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION
    ):
        reasons.append("maximum_displacement_too_large")
    return tuple(reasons)


def homography_safety_violations(
    result: RegistrationResult,
    *,
    width: int,
    height: int,
    output_crop_fraction: float = REGISTRATION_OUTPUT_CENTRAL_FRACTION,
) -> tuple[str, ...]:
    """Return deterministic reasons that make a homography unsafe for output."""

    if result.method != "homography":
        raise ValueError("homography safety requires a homography result")
    return _registration_safety_violations(
        result,
        width=width,
        height=height,
        output_crop_fraction=output_crop_fraction,
    )


def similarity_safety_violations(
    result: RegistrationResult,
    *,
    width: int,
    height: int,
    output_crop_fraction: float = REGISTRATION_OUTPUT_CENTRAL_FRACTION,
) -> tuple[str, ...]:
    """Return deterministic reasons that make a similarity transform unsafe."""

    if result.method != "similarity" or result.target_to_input_matrix is None:
        raise ValueError("similarity safety requires a similarity result")
    matrix = np.asarray(result.target_to_input_matrix, dtype=np.float64)
    linear = matrix[:2, :2]
    determinant = float(np.linalg.det(linear))
    scale = math.sqrt(determinant) if determinant > 0.0 else float("nan")
    rotation = math.degrees(math.atan2(linear[1, 0], linear[0, 0]))
    reasons = list(
        _registration_safety_violations(
            result,
            width=width,
            height=height,
            output_crop_fraction=output_crop_fraction,
        )
    )
    if not REGISTRATION_SIMILARITY_SCALE_MIN <= scale <= REGISTRATION_SIMILARITY_SCALE_MAX:
        reasons.append("scale_out_of_bounds")
    if abs(rotation) > REGISTRATION_SIMILARITY_ROTATION_MAX_DEGREES:
        reasons.append("rotation_out_of_bounds")
    return tuple(reasons)


def translation_safety_violations(
    result: RegistrationResult,
    *,
    width: int,
    height: int,
    output_crop_fraction: float = REGISTRATION_OUTPUT_CENTRAL_FRACTION,
) -> tuple[str, ...]:
    """Return deterministic reasons that make a pure translation unsafe."""

    if result.method != "translation" or result.target_to_input_matrix is None:
        raise ValueError("translation safety requires a translation result")
    matrix = np.asarray(result.target_to_input_matrix, dtype=np.float64)
    if matrix.shape != (2, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("translation result has an invalid matrix")
    reasons: list[str] = []
    if not np.allclose(matrix[:, :2], np.eye(2), rtol=0.0, atol=1e-12):
        reasons.append("non_translation_linear_component")
    if (
        result.phase_response is None
        or not math.isfinite(result.phase_response)
        or result.phase_response < REGISTRATION_TRANSLATION_PHASE_RESPONSE_MIN
    ):
        reasons.append("insufficient_phase_response")
    valid_fraction = float(
        np.mean(
            common_output_crop(result.valid_mask, output_crop_fraction) == 255
        )
    )
    if valid_fraction < REGISTRATION_MIN_CROPPED_VALID_FRACTION:
        reasons.append("incomplete_cropped_support")
    diagonal = math.hypot(width, height)
    if (
        result.displacement_p95_px
        > diagonal * REGISTRATION_MAX_P95_DIAGONAL_FRACTION
    ):
        reasons.append("p95_displacement_too_large")
    if (
        result.displacement_max_px
        > diagonal * REGISTRATION_MAX_DISPLACEMENT_DIAGONAL_FRACTION
    ):
        reasons.append("maximum_displacement_too_large")
    return tuple(reasons)
