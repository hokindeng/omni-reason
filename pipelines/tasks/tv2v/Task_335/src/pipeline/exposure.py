from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    GAMMA,
    HIGH_PERCENTILE,
    LOW_PERCENTILE,
    SHORT_EXPOSURE,
    TONE_MAP_COEFFICIENT,
)


@dataclass(frozen=True)
class NormalizationBounds:
    low: float
    high: float


@dataclass(frozen=True)
class ExposurePair:
    input_frames: np.ndarray
    target_frames: np.ndarray
    bounds: NormalizationBounds


def validate_hdr_sequence(frames: np.ndarray, *, expected_frames: int = 24) -> None:
    if not isinstance(frames, np.ndarray):
        raise TypeError("HDR sequence must be a numpy array")
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("HDR sequence must have shape [frames, height, width, 3]")
    if frames.shape[0] != expected_frames:
        raise ValueError(f"HDR sequence must contain exactly {expected_frames} frames")
    if frames.shape[1] <= 0 or frames.shape[2] <= 0:
        raise ValueError("HDR sequence dimensions must be positive")
    if not np.issubdtype(frames.dtype, np.floating):
        raise ValueError("HDR sequence must use floating-point linear values")
    if not np.isfinite(frames).all():
        raise ValueError("HDR sequence contains NaN or infinity")


def clamp_render_noise(frames: np.ndarray) -> np.ndarray:
    """Match the frozen official preprocessing by clamping negative render noise."""
    validate_hdr_sequence(frames)
    return np.clip(frames.astype(np.float64), 0.0, None)


def normalization_bounds(frames: np.ndarray) -> NormalizationBounds:
    first = clamp_render_noise(frames)[0]
    low = float(np.percentile(first, LOW_PERCENTILE))
    high = float(np.percentile(first, HIGH_PERCENTILE))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError("first-frame percentile normalization is degenerate")
    return NormalizationBounds(low=low, high=high)


def normalize_hdr(frames: np.ndarray, bounds: NormalizationBounds) -> np.ndarray:
    scale = bounds.high - bounds.low
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("normalization bounds are invalid")
    return np.clip((clamp_render_noise(frames) - bounds.low) / scale, 0.0, 1.0)


def _short_exposure(normalized: np.ndarray) -> np.ndarray:
    return np.power(
        np.clip(normalized * SHORT_EXPOSURE, 0.0, 1.0),
        1.0 / GAMMA,
    )


def _tone_map(normalized: np.ndarray) -> np.ndarray:
    coefficient = TONE_MAP_COEFFICIENT
    return np.log1p(coefficient * normalized) / np.log1p(coefficient)


def _uint8(frames: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(frames, 0.0, 1.0) * 255.0).astype(np.uint8)


def render_exposure_pair(frames: np.ndarray) -> ExposurePair:
    bounds = normalization_bounds(frames)
    normalized = normalize_hdr(frames, bounds)
    return ExposurePair(
        input_frames=_uint8(_tone_map(normalized)),
        target_frames=_uint8(_short_exposure(normalized)),
        bounds=bounds,
    )


def _mean_saturation(frames: np.ndarray) -> float:
    values = frames.astype(np.float64) / 255.0
    maximum = values.max(axis=3)
    minimum = values.min(axis=3)
    return float(np.mean(np.divide(
        maximum - minimum,
        maximum,
        out=np.zeros_like(maximum),
        where=maximum > 0,
    )))


def _colorfulness(frames: np.ndarray) -> float:
    values = frames.astype(np.float64)
    red, green, blue = (values[..., index] for index in range(3))
    rg = red - green
    yb = 0.5 * (red + green) - blue
    return float(
        np.sqrt(np.var(rg) + np.var(yb))
        + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    )


def _edge_correlation(first: np.ndarray, second: np.ndarray) -> float:
    weights = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float64)
    first_luma = np.tensordot(first.astype(np.float64), weights, axes=([-1], [0]))
    second_luma = np.tensordot(second.astype(np.float64), weights, axes=([-1], [0]))
    first_edges = np.concatenate(
        (np.diff(first_luma, axis=1).ravel(), np.diff(first_luma, axis=2).ravel())
    )
    second_edges = np.concatenate(
        (np.diff(second_luma, axis=1).ravel(), np.diff(second_luma, axis=2).ravel())
    )
    if first_edges.std() == 0 or second_edges.std() == 0:
        return 0.0
    return float(np.corrcoef(first_edges, second_edges)[0, 1])


def appearance_metrics(pair: ExposurePair) -> dict[str, float]:
    input_values = pair.input_frames.astype(np.float64)
    target_values = pair.target_frames.astype(np.float64)
    input_saturation = _mean_saturation(pair.input_frames)
    target_saturation = _mean_saturation(pair.target_frames)
    input_luma = float(input_values.mean())
    target_luma = float(target_values.mean())
    return {
        "input_mean_luma_u8": input_luma,
        "target_mean_luma_u8": target_luma,
        "input_mean_saturation": input_saturation,
        "target_mean_saturation": target_saturation,
        "target_saturation_lift": target_saturation - input_saturation,
        "input_colorfulness": _colorfulness(pair.input_frames),
        "target_colorfulness": _colorfulness(pair.target_frames),
        "input_highlight_fraction": float(np.mean(input_values >= 250.0)),
        "target_highlight_fraction": float(np.mean(target_values >= 250.0)),
        "input_luma_reduction_u8": input_luma - target_luma,
        "spatial_edge_correlation": _edge_correlation(
            pair.input_frames,
            pair.target_frames,
        ),
    }
