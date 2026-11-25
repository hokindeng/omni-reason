"""Deterministic selective GSO background-contrast policy."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .config import TASK_ID, TASK_NAME

POLICY_VERSION = "gso-background-contrast-v2"
BASE_REPAIR_ID_LIST_SHA256 = (
    "c3c7254c8cae069dfdc798bf262091fb6f1a12c5378f79c69e475cbc0aeecfdb"
)
INTERIOR_REPAIR_ID_LIST_SHA256 = (
    "4ef810ab8901d1ae4b5cf8c3e4298e48dafefc35571725877f9625ab55d8897c"
)
REPAIR_ID_LIST_SHA256 = (
    "2d5a84ce06a8cd79acc0dd24991486c69ce6acae876461ced3fdec8e7ae45a1f"
)
PALETTE_GRAY_SRGB = (208, 128, 48)
ANALYSIS_RESOLUTION = 128
RGB_DELTA_THRESHOLD = 16
MAXIMUM_LOW_CONTRAST_FRACTION = 0.5

BASE_REPAIR_ORDINALS = frozenset({
    8065, 8066, 8070, 8087, 8093, 8094, 8098, 8101, 8137, 8144, 8149, 8175, 8176,
    8177, 8178, 8179, 8180, 8181, 8240, 8245, 8276, 8348, 8365, 8388, 8393, 8409,
    8416, 8417, 8424, 8427, 8440, 8446, 8460, 8473, 8476, 8496, 8497, 8521, 8539,
    8546, 8555, 8564, 8574, 8589, 8596, 8597, 8598, 8599, 8600, 8601, 8602, 8603,
    8604, 8605, 8606, 8607, 8608, 8609, 8610, 8611, 8612, 8613, 8614, 8615, 8616,
    8617, 8618, 8619, 8620, 8622, 8623, 8624, 8625, 8626, 8646, 8647, 8663, 8667,
    8674, 8676, 8683, 8685, 8693, 8695, 8697, 8699, 8702, 8703, 8704, 8705, 8721,
    8722, 8723, 8729, 8732, 8744, 8745, 8765, 8770, 8773, 8774, 8777, 8778, 8780,
    8790, 8795, 8797, 8798, 8802, 8810, 8822, 8850, 8868, 8869, 8870, 8886, 8891,
    8938, 8945, 8948, 8954, 8957, 8958, 8961, 9023, 9025, 9051, 9054, 9055, 9062,
    9063, 9065, 9068, 9076, 9085,
})
INTERIOR_REPAIR_ORDINALS = frozenset({
    8061, 8078, 8080, 8085, 8086, 8088, 8126, 8166, 8191, 8203, 8237, 8239, 8259,
    8263, 8300, 8340, 8362, 8404, 8453, 8495, 8547, 8563, 8632, 8730, 8731, 8764,
    8768, 8771, 8785, 8787, 8789, 8796, 8805, 8820, 8827, 8864, 8909, 8927, 8930,
    8940, 8941, 8947, 8949, 8962, 8964, 9006, 9010, 9015, 9028, 9029, 9078, 9082,
})
REPAIR_ORDINALS = BASE_REPAIR_ORDINALS | INTERIOR_REPAIR_ORDINALS


def sample_id(ordinal: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def repair_sample_ids() -> tuple[str, ...]:
    return tuple(sample_id(ordinal) for ordinal in sorted(REPAIR_ORDINALS))


def repair_id_list_sha256() -> str:
    payload = "".join(f"{value}\n" for value in repair_sample_ids())
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _ordinal_list_sha256(ordinals: frozenset[int]) -> str:
    payload = "".join(f"{sample_id(value)}\n" for value in sorted(ordinals))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_policy_contract() -> None:
    if len(BASE_REPAIR_ORDINALS) != 135:
        raise ValueError("background_contrast_base_repair_count_mismatch")
    if len(INTERIOR_REPAIR_ORDINALS) != 52:
        raise ValueError("background_contrast_interior_repair_count_mismatch")
    if BASE_REPAIR_ORDINALS & INTERIOR_REPAIR_ORDINALS:
        raise ValueError("background_contrast_repair_sets_overlap")
    if len(REPAIR_ORDINALS) != 187:
        raise ValueError("background_contrast_repair_count_mismatch")
    if _ordinal_list_sha256(BASE_REPAIR_ORDINALS) != BASE_REPAIR_ID_LIST_SHA256:
        raise ValueError("background_contrast_base_repair_id_hash_mismatch")
    if (
        _ordinal_list_sha256(INTERIOR_REPAIR_ORDINALS)
        != INTERIOR_REPAIR_ID_LIST_SHA256
    ):
        raise ValueError("background_contrast_interior_repair_id_hash_mismatch")
    if repair_id_list_sha256() != REPAIR_ID_LIST_SHA256:
        raise ValueError("background_contrast_repair_id_hash_mismatch")
    if PALETTE_GRAY_SRGB != tuple(sorted(PALETTE_GRAY_SRGB, reverse=True)):
        raise ValueError("background_contrast_palette_order_mismatch")


def is_repair_sample(sample: str) -> bool:
    prefix = f"{TASK_ID}_{TASK_NAME}_"
    if not sample.startswith(prefix):
        return False
    suffix = sample.removeprefix(prefix)
    return len(suffix) == 9 and suffix.isdigit() and int(suffix) in REPAIR_ORDINALS


def read_rgba(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4 or image.dtype != np.uint8:
        raise ValueError("gso_background_rgba_unreadable")
    if not np.any(image[:, :, 3] >= 128):
        raise ValueError("gso_background_rgba_empty_foreground")
    return image


def composite_rgba(rgba: np.ndarray, gray_srgb: int) -> np.ndarray:
    if not 0 <= gray_srgb <= 255:
        raise ValueError("gso_background_gray_out_of_range")
    alpha = rgba[:, :, 3:4].astype(np.uint32)
    foreground = rgba[:, :, :3].astype(np.uint32)
    background = np.uint32(gray_srgb)
    composited = (foreground * alpha + background * (255 - alpha) + 127) // 255
    return composited.astype(np.uint8)


def _boundary(alpha: np.ndarray) -> np.ndarray:
    opaque = (alpha >= 128).astype(np.uint8)
    eroded = cv2.erode(opaque, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT)
    boundary = opaque.astype(bool) & ~eroded.astype(bool)
    if not np.any(boundary):
        raise ValueError("gso_background_empty_boundary")
    return boundary


def _srgb_to_linear(values: np.ndarray) -> np.ndarray:
    normalized = values.astype(np.float32) / 255.0
    return np.where(
        normalized <= 0.04045,
        normalized / 12.92,
        ((normalized + 0.055) / 1.055) ** 2.4,
    )


def _percentile_values(values: np.ndarray) -> tuple[float, float]:
    ordered = np.sort(values)
    p10 = ordered[int(0.10 * (len(ordered) - 1))]
    median = ordered[len(ordered) // 2]
    return float(p10), float(median)


def _analyze_rgb_alpha(rgb_bgr: np.ndarray, alpha_full: np.ndarray, gray_srgb: int) -> dict:
    size = (ANALYSIS_RESOLUTION, ANALYSIS_RESOLUTION)
    rgb = cv2.resize(rgb_bgr, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha_full, size, interpolation=cv2.INTER_AREA)
    boundary = _boundary(alpha)
    kernel = np.ones((3, 3), np.uint8)

    rgb_delta = np.max(np.abs(rgb.astype(np.int16) - int(gray_srgb)), axis=2).astype(np.uint8)
    aligned_rgb_delta = cv2.dilate(rgb_delta, kernel)[boundary]
    rgb_p10, rgb_median = _percentile_values(aligned_rgb_delta)

    linear_bgr = _srgb_to_linear(rgb)
    linear_luma = (
        0.0722 * linear_bgr[:, :, 0]
        + 0.7152 * linear_bgr[:, :, 1]
        + 0.2126 * linear_bgr[:, :, 2]
    )
    background_linear = float(_srgb_to_linear(np.array([gray_srgb], dtype=np.uint8))[0])
    luma_gap = np.abs(linear_luma - background_linear).astype(np.float32)
    aligned_luma_gap = cv2.dilate(luma_gap, np.ones((3, 3), np.float32))[boundary]
    luma_p10, luma_median = _percentile_values(aligned_luma_gap)

    return {
        "boundary_pixels": int(boundary.sum()),
        "low_contrast_fraction": round(
            float(np.mean(aligned_rgb_delta < RGB_DELTA_THRESHOLD)), 8
        ),
        "rgb_delta_p10_255": int(rgb_p10),
        "rgb_delta_median_255": int(rgb_median),
        "linear_luma_gap_p10": round(luma_p10, 8),
        "linear_luma_gap_median": round(luma_median, 8),
    }


def analyze_frame(rgba: np.ndarray, gray_srgb: int) -> dict:
    return _analyze_rgb_alpha(composite_rgba(rgba, gray_srgb), rgba[:, :, 3], gray_srgb)


def analyze_encoded_video(
    video_path: Path,
    frame_names: list[str],
    foregrounds: dict[str, np.ndarray],
    role: str,
    azimuth_by_name: dict[str, float],
    gray_srgb: int,
) -> list[dict]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("gso_background_candidate_video_unreadable")
    views = []
    try:
        for frame_index, name in enumerate(frame_names):
            success, frame = capture.read()
            if not success or frame is None:
                raise ValueError("gso_background_candidate_video_frame_count_failed")
            views.append({
                "role": role,
                "frame_index": frame_index,
                "azimuth_degrees": float(azimuth_by_name[name]),
                **_analyze_rgb_alpha(frame, foregrounds[name][:, :, 3], gray_srgb),
            })
        success, _ = capture.read()
        if success:
            raise ValueError("gso_background_candidate_video_frame_count_failed")
    finally:
        capture.release()
    return views


def candidate_result(gray_srgb: int, view_metrics: list[dict]) -> dict:
    if not view_metrics:
        raise ValueError("gso_background_candidate_views_missing")
    worst = max(
        view_metrics,
        key=lambda value: (
            value["low_contrast_fraction"],
            -value["rgb_delta_median_255"],
            value["role"],
            -value["frame_index"],
        ),
    )
    return {
        "background_gray_srgb": gray_srgb,
        "background_rgb_srgb": [gray_srgb, gray_srgb, gray_srgb],
        "passes_every_view": all(
            value["low_contrast_fraction"] < MAXIMUM_LOW_CONTRAST_FRACTION
            for value in view_metrics
        ),
        "maximum_view_low_contrast_fraction": max(
            value["low_contrast_fraction"] for value in view_metrics
        ),
        "minimum_view_rgb_delta_p10_255": min(
            value["rgb_delta_p10_255"] for value in view_metrics
        ),
        "minimum_view_rgb_delta_median_255": min(
            value["rgb_delta_median_255"] for value in view_metrics
        ),
        "minimum_view_linear_luma_gap_p10": min(
            value["linear_luma_gap_p10"] for value in view_metrics
        ),
        "minimum_view_linear_luma_gap_median": min(
            value["linear_luma_gap_median"] for value in view_metrics
        ),
        "worst_view": worst,
        "views": view_metrics,
    }


def choose_lightest_passing(candidate_results: list[dict]) -> dict:
    by_gray = {int(result["background_gray_srgb"]): result for result in candidate_results}
    if set(by_gray) != set(PALETTE_GRAY_SRGB):
        raise ValueError("gso_background_candidate_set_mismatch")
    for gray in PALETTE_GRAY_SRGB:
        if bool(by_gray[gray]["passes_every_view"]):
            return by_gray[gray]
    raise ValueError("gso_background_contrast_failed")


def foreground_sha256(paths: dict[str, Path]) -> str:
    digest = hashlib.sha256()
    for name in sorted(paths):
        rgba = read_rgba(paths[name])
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(f"{rgba.shape}:{rgba.dtype}".encode("ascii"))
        digest.update(b"\0")
        digest.update(rgba.tobytes(order="C"))
    return digest.hexdigest()


def write_composited_frames(
    foregrounds: dict[str, np.ndarray],
    gray_srgb: int,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, rgba in foregrounds.items():
        destination = output_dir / f"{name}.png"
        if not cv2.imwrite(str(destination), composite_rgba(rgba, gray_srgb)):
            raise ValueError("gso_background_composite_write_failed")


def diagnostics(
    foreground_paths: dict[str, Path],
    candidate_results: list[dict],
) -> dict:
    selected = choose_lightest_passing(candidate_results)
    gray = int(selected["background_gray_srgb"])
    return {
        "policy_version": POLICY_VERSION,
        "base_repair_id_list_sha256": BASE_REPAIR_ID_LIST_SHA256,
        "interior_repair_id_list_sha256": INTERIOR_REPAIR_ID_LIST_SHA256,
        "repair_id_list_sha256": REPAIR_ID_LIST_SHA256,
        "analysis_resolution": ANALYSIS_RESOLUTION,
        "metric_source": "decoded H.264/yuv420p candidate videos",
        "alignment_neighborhood": "maximum RGB/luma delta in 3x3 around alpha>=128 boundary",
        "rgb_delta_threshold_255": RGB_DELTA_THRESHOLD,
        "maximum_low_contrast_fraction_exclusive": MAXIMUM_LOW_CONTRAST_FRACTION,
        "palette_rgb_srgb": [[value, value, value] for value in PALETTE_GRAY_SRGB],
        "selected_background_rgb_srgb": [gray, gray, gray],
        "foreground_rgba_sha256": foreground_sha256(foreground_paths),
        "candidate_results": candidate_results,
    }


def select_and_composite(
    foreground_paths: dict[str, Path],
    views: list[dict],
    output_dir: Path,
) -> dict:
    validate_policy_contract()
    if not foreground_paths or not views:
        raise ValueError("gso_background_missing_frames_or_views")
    unknown = sorted({str(view["frame"]) for view in views} - foreground_paths.keys())
    if unknown:
        raise ValueError(f"gso_background_unknown_view_frame:{unknown[0]}")

    foregrounds = {name: read_rgba(path) for name, path in foreground_paths.items()}
    candidate_results = []
    for gray in PALETTE_GRAY_SRGB:
        frame_metrics = {name: analyze_frame(rgba, gray) for name, rgba in foregrounds.items()}
        view_metrics = []
        for view in views:
            name = str(view["frame"])
            view_metrics.append({
                "role": str(view["role"]),
                "frame_index": int(view["frame_index"]),
                "azimuth_degrees": float(view["azimuth_degrees"]),
                **frame_metrics[name],
            })
        candidate_results.append(candidate_result(gray, view_metrics))

    selected = choose_lightest_passing(candidate_results)
    gray = int(selected["background_gray_srgb"])
    write_composited_frames(foregrounds, gray, output_dir)
    result = diagnostics(foreground_paths, candidate_results)
    result["metric_source"] = "pre-encode synthetic regression"
    return result
