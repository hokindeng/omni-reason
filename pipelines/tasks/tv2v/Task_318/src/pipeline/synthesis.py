"""Deterministic, temporally varying linear-light flare synthesis."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SynthesisParameters:
    scale: float
    rotation_start_degrees: float
    rotation_end_degrees: float
    center_start_x: float
    center_start_y: float
    center_end_x: float
    center_end_y: float
    intensity_base: float
    intensity_amplitude: float
    intensity_phase: float

    def as_metadata(self) -> dict[str, float]:
        return asdict(self)


def parameters_from_seed(seed: int) -> SynthesisParameters:
    rng = np.random.default_rng(seed)
    start = rng.uniform((0.15, 0.15), (0.85, 0.85))
    delta = rng.uniform((-0.30, -0.22), (0.30, 0.22))
    end = np.clip(start + delta, 0.05, 0.95)
    return SynthesisParameters(
        scale=float(rng.uniform(0.55, 1.10)),
        rotation_start_degrees=float(rng.uniform(-18.0, 18.0)),
        rotation_end_degrees=float(rng.uniform(-18.0, 18.0)),
        center_start_x=float(start[0]),
        center_start_y=float(start[1]),
        center_end_x=float(end[0]),
        center_end_y=float(end[1]),
        intensity_base=float(rng.uniform(1.05, 2.40)),
        intensity_amplitude=float(rng.uniform(0.24, 0.66)),
        intensity_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
    )


def srgb_to_linear(value: np.ndarray) -> np.ndarray:
    value = value.astype(np.float32) / 255.0
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0.0, 1.0)
    encoded = np.where(value <= 0.0031308, 12.92 * value, 1.055 * value ** (1.0 / 2.4) - 0.055)
    return np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)


def load_flare(path: str) -> tuple[np.ndarray, np.ndarray]:
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"unreadable flare asset: {path}")
    if raw.ndim != 3 or raw.shape[2] not in {3, 4}:
        raise ValueError(f"flare asset must be RGB/RGBA: {path}")
    rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
    linear = srgb_to_linear(rgb)
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3].astype(np.float32) / 255.0
    else:
        alpha = np.ones(raw.shape[:2], dtype=np.float32)
    if float(np.max(linear * alpha[:, :, None])) <= 0.0:
        raise ValueError(f"flare asset has no positive energy: {path}")
    return linear, alpha


def _smoothstep(value: float) -> float:
    return value * value * (3.0 - 2.0 * value)


def render_flare(
    flare_linear: np.ndarray,
    flare_alpha: np.ndarray,
    width: int,
    height: int,
    frame_index: int,
    frame_count: int,
    parameters: SynthesisParameters,
) -> np.ndarray:
    if frame_count < 2 or not 0 <= frame_index < frame_count:
        raise ValueError("invalid temporal index")
    progress = _smoothstep(frame_index / (frame_count - 1))
    center_x = (1.0 - progress) * parameters.center_start_x + progress * parameters.center_end_x
    center_y = (1.0 - progress) * parameters.center_start_y + progress * parameters.center_end_y
    angle = (1.0 - progress) * parameters.rotation_start_degrees + progress * parameters.rotation_end_degrees
    source_height, source_width = flare_alpha.shape
    target_diagonal = float(np.hypot(width, height)) * parameters.scale
    source_diagonal = float(np.hypot(source_width, source_height))
    scale = target_diagonal / source_diagonal
    matrix = cv2.getRotationMatrix2D((source_width / 2.0, source_height / 2.0), angle, scale)
    matrix[0, 2] += center_x * width - source_width / 2.0
    matrix[1, 2] += center_y * height - source_height / 2.0
    warped_rgb = cv2.warpAffine(
        flare_linear,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    warped_alpha = cv2.warpAffine(
        flare_alpha,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    intensity = parameters.intensity_base + parameters.intensity_amplitude * np.sin(
        2.0 * np.pi * progress + parameters.intensity_phase
    )
    return warped_rgb * warped_alpha[:, :, None] * float(max(0.05, intensity))


def composite_frame(clean_rgb: np.ndarray, flare_energy: np.ndarray) -> np.ndarray:
    if clean_rgb.shape != flare_energy.shape:
        raise ValueError("clean frame and flare energy geometry differ")
    return linear_to_srgb(srgb_to_linear(clean_rgb) + flare_energy)
