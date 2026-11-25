"""Read source flow fields and render the fixed Task 120 HSV visualization."""
from __future__ import annotations

import struct

import cv2
import numpy as np


FLO_MAGIC = 202021.25
FLOW_POOL_BLOCK_SIZE = 2
SATURATION_GAMMA = 0.5


def read_flo(raw: bytes, label: str = "flow") -> np.ndarray:
    if len(raw) < 12:
        raise ValueError(f"{label}: truncated .flo header")
    magic, width, height = struct.unpack("<fii", raw[:12])
    if magic != FLO_MAGIC:
        raise ValueError(f"{label}: invalid .flo magic {magic}")
    if width <= 0 or height <= 0:
        raise ValueError(f"{label}: invalid dimensions {width}x{height}")
    expected = 12 + width * height * 2 * 4
    if len(raw) != expected:
        raise ValueError(f"{label}: expected {expected} bytes, got {len(raw)}")
    flow = np.frombuffer(raw, dtype="<f4", offset=12).reshape(height, width, 2).copy()
    if not np.isfinite(flow).all():
        raise ValueError(f"{label}: non-finite vectors")
    return flow


def decode_mask(raw: bytes | None, shape: tuple[int, int], label: str) -> np.ndarray:
    if raw is None:
        return np.zeros(shape, dtype=bool)
    mask = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != shape:
        raise ValueError(f"{label}: invalid mask or shape mismatch")
    return mask > 0


def render_flow_hsv(flow: np.ndarray, invalid: np.ndarray, magnitude_scale_px: float) -> np.ndarray:
    if magnitude_scale_px <= 0:
        raise ValueError("magnitude_scale_px must be positive")
    height, width = invalid.shape
    block_size = FLOW_POOL_BLOCK_SIZE
    if height % block_size or width % block_size:
        raise ValueError(
            f"{block_size}x{block_size} flow visualization requires divisible geometry"
        )
    valid = ~invalid
    blocks = flow.reshape(
        height // block_size,
        block_size,
        width // block_size,
        block_size,
        2,
    )
    valid_blocks = valid.reshape(
        height // block_size,
        block_size,
        width // block_size,
        block_size,
    )
    counts = valid_blocks.sum(axis=(1, 3))
    sums = (blocks * valid_blocks[..., None]).sum(axis=(1, 3))
    pooled = np.divide(
        sums,
        counts[..., None],
        out=np.zeros_like(sums),
        where=counts[..., None] > 0,
    )
    chroma_aligned_flow = np.repeat(
        np.repeat(pooled, block_size, axis=0),
        block_size,
        axis=1,
    )
    u, v = chroma_aligned_flow[..., 0], chroma_aligned_flow[..., 1]
    magnitude = np.hypot(u, v)
    angle = np.arctan2(v, u)
    hsv = np.empty((*flow.shape[:2], 3), dtype=np.uint8)
    hsv[..., 0] = np.mod((angle + np.pi) * (180.0 / (2.0 * np.pi)), 180).astype(np.uint8)
    # Square-root compression keeps low motion visible without letting small background vectors
    # dominate the image. At the fixed 40 px scale, 1 px maps to about 16% saturation instead of
    # the former fourth-root mapping's 40%, while zero and >=40 px retain their exact endpoints.
    normalized = np.power(
        np.clip(magnitude / magnitude_scale_px, 0, None), SATURATION_GAMMA
    )
    hsv[..., 1] = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
    hsv[..., 2] = 255
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    rgb[invalid] = 0
    return rgb
