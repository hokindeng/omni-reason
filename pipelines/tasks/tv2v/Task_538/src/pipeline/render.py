"""Frame-level stereo layout and fixed metric-depth rendering."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

from .config import DEFAULT_CONFIG, PipelineConfig


def decode_rgb(payload: bytes, *, config: PipelineConfig = DEFAULT_CONFIG) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        if image.mode != "RGB" or image.size != (config.source_width, config.source_height):
            raise ValueError("TartanAir V2 front RGB must be 640x640 RGB")
        return np.asarray(image, dtype=np.uint8).copy()


def decode_depth(payload: bytes, *, config: PipelineConfig = DEFAULT_CONFIG) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        packed = np.asarray(image).copy()
    if packed.shape != (config.source_height, config.source_width, 4) or packed.dtype != np.uint8:
        raise ValueError("TartanAir V2 packed depth must be 640x640 RGBA uint8")
    return np.ascontiguousarray(packed).view("<f4").reshape(config.source_height, config.source_width)


def stereo_frame(
    left: np.ndarray, right: np.ndarray, *, config: PipelineConfig = DEFAULT_CONFIG
) -> np.ndarray:
    expected = (config.source_height, config.source_width, 3)
    if left.shape != expected or right.shape != expected:
        raise ValueError("left/right RGB geometry drift")
    if left.dtype != np.uint8 or right.dtype != np.uint8:
        raise ValueError("left/right RGB must be uint8")
    return np.ascontiguousarray(np.concatenate((left, right), axis=1))


def depth_to_turbo(
    depth_m: np.ndarray, *, config: PipelineConfig = DEFAULT_CONFIG
) -> np.ndarray:
    config.validate()
    if depth_m.shape != (config.target_height, config.target_width) or depth_m.dtype.kind != "f":
        raise ValueError("left depth geometry/type drift")
    valid = np.isfinite(depth_m) & (depth_m > 0.0)
    normalized = np.clip(depth_m, 0.0, config.maximum_depth_m) / config.maximum_depth_m
    scalar = np.rint(np.where(valid, normalized, 0.0) * 255.0).astype(np.uint8)
    rgb = cv2.applyColorMap(scalar, cv2.COLORMAP_TURBO)[..., ::-1].copy()
    rgb[~valid] = 0
    return rgb


def valid_depth_fraction(depth_m: np.ndarray) -> float:
    return float(np.mean(np.isfinite(depth_m) & (depth_m > 0.0)))


def expected_disparity_px(
    depth_m: np.ndarray, *, config: PipelineConfig = DEFAULT_CONFIG
) -> np.ndarray:
    """Metric stereo witness, d=fx*B/Z; invalid depth maps to NaN."""
    depth = np.asarray(depth_m, dtype=np.float32)
    result = np.full(depth.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    result[valid] = config.disparity_numerator_px_m / depth[valid]
    return result
