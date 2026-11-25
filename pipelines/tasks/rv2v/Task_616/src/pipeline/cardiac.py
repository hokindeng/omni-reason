"""Deterministic cycle analysis from per-frame LV masks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, savgol_filter


@dataclass(frozen=True)
class CardiacAnalysis:
    raw_area: np.ndarray
    smoothed_area: np.ndarray
    normalized_volume: np.ndarray
    phases: tuple[str, ...]
    ed_frames: tuple[int, ...]
    es_frames: tuple[int, ...]
    median_confidence: float
    area_ratio_min: float
    area_ratio_max: float
    temporal_area_range_ratio: float


def _odd_window(length: int) -> int:
    window = min(15, length if length % 2 else length - 1)
    return max(5, window)


def analyze_masks(
    masks: np.ndarray,
    frame_confidence: np.ndarray,
    *,
    min_confidence: float = 0.70,
) -> CardiacAnalysis:
    if masks.ndim != 3 or masks.dtype != bool or len(masks) < 20:
        raise ValueError("LV masks must be bool [time,height,width] with >=20 frames")
    if frame_confidence.shape != (len(masks),):
        raise ValueError("frame confidence does not match masks")
    area = masks.sum(axis=(1, 2)).astype(np.float64)
    pixels = float(masks.shape[1] * masks.shape[2])
    ratio_min = float(area.min() / pixels)
    ratio_max = float(area.max() / pixels)
    range_ratio = float((area.max() - area.min()) / pixels)
    confidence = float(np.median(frame_confidence))
    if confidence < min_confidence:
        raise ValueError(f"segmentation confidence too low: {confidence:.4f}")
    if ratio_min < 0.005 or ratio_max > 0.70:
        raise ValueError(
            f"LV mask area outside safe range: min={ratio_min:.4f}, max={ratio_max:.4f}"
        )
    if range_ratio < 0.008:
        raise ValueError(f"LV mask temporal range too small: {range_ratio:.4f}")

    smoothed = savgol_filter(area, _odd_window(len(area)), 3, mode="interp")
    robust_low, robust_high = np.percentile(smoothed, [5, 95])
    robust_range = float(robust_high - robust_low)
    prominence = max(8.0, 0.20 * robust_range)
    ed = find_peaks(smoothed, distance=18, prominence=prominence)[0]
    es = find_peaks(-smoothed, distance=18, prominence=prominence)[0]
    if len(ed) < 2 or len(es) < 2:
        raise ValueError(
            f"insufficient cardiac extrema: ED={len(ed)}, ES={len(es)}"
        )

    derivative = np.gradient(smoothed)
    phases = tuple("systole" if value < 0 else "diastole" for value in derivative)
    volume = np.power(np.maximum(smoothed, 0.0), 1.5)
    vmin, vmax = float(volume.min()), float(volume.max())
    if vmax <= vmin:
        raise ValueError("normalized LV volume proxy is degenerate")
    normalized = (volume - vmin) / (vmax - vmin)
    return CardiacAnalysis(
        raw_area=area,
        smoothed_area=smoothed,
        normalized_volume=normalized,
        phases=phases,
        ed_frames=tuple(int(value) for value in ed),
        es_frames=tuple(int(value) for value in es),
        median_confidence=confidence,
        area_ratio_min=ratio_min,
        area_ratio_max=ratio_max,
        temporal_area_range_ratio=range_ratio,
    )
