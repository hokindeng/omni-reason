from __future__ import annotations

import math
import cv2
import numpy as np

from .config import CompositeProfile


def rgb_to_yiq(rgb: np.ndarray) -> np.ndarray:
    value = np.asarray(rgb, dtype=np.float32) / 255.0
    matrix = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], dtype=np.float32)
    return value @ matrix.T


def yiq_to_rgb(yiq: np.ndarray) -> np.ndarray:
    matrix = np.array([[1.0, 0.956, 0.621], [1.0, -0.272, -0.647], [1.0, -1.106, 1.703]], dtype=np.float32)
    return np.clip(yiq @ matrix.T, 0.0, 1.0)


def _blur(value: np.ndarray, bandwidth: float) -> np.ndarray:
    # The normalized bandwidth controls a small deterministic horizontal LPF.
    radius = max(1, int(round(1.0 / max(bandwidth, 1e-3))))
    kernel = 2 * radius + 1
    return cv2.GaussianBlur(value, (kernel, 1), 0, borderType=cv2.BORDER_REFLECT)


def simulate_composite_artifacts(frame: np.ndarray, profile: CompositeProfile, frame_index: int = 0) -> np.ndarray:
    """Simulate CVBS Y/C separation errors (dot crawl, cross-colour, cross-luma).

    The carrier is represented at a normalized spatial frequency, making this
    model resolution-independent and suitable for deterministic dataset creation.
    No random state is used: identical frame/profile/index values produce bytes
    identical results.
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must have shape HxWx3")
    yiq = rgb_to_yiq(frame)
    y, i, q = yiq[..., 0], yiq[..., 1], yiq[..., 2]
    h, w = y.shape
    x = np.arange(w, dtype=np.float32)[None, :]
    line = np.arange(h, dtype=np.float32)[:, None]
    phase = 2.0 * math.pi * (profile.chroma_frequency * x + profile.line_phase * line + profile.frame_phase * frame_index)
    carrier_i = np.cos(phase)
    carrier_q = np.sin(phase)
    composite = y + i * carrier_i + q * carrier_q
    # Imperfect Y/C separation leaves carrier energy in luma and chroma energy
    # in the recovered colour channels. The line filter creates moving dots.
    recovered_y = _blur(composite, profile.luma_bandwidth)
    recovered_chroma = composite - _blur(composite, profile.chroma_bandwidth)
    recovered_i = recovered_chroma * carrier_i * (1.0 + profile.separation_leak)
    recovered_q = recovered_chroma * carrier_q * (1.0 + profile.separation_leak)
    decoded = np.stack((recovered_y, recovered_i, recovered_q), axis=-1)
    return (yiq_to_rgb(decoded) * 255.0 + 0.5).astype(np.uint8)
