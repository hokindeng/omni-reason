"""Deterministic array-to-RGB mappings frozen for Task 434 Gate A.

This module intentionally implements only pure array transforms.  Reading the
public HDF5 objects, validating their ``id`` arrays, and encoding MP4 media are
Gate B work and remain fail closed in ``scripts/generate.py``.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .config import (
    EXPECTED_GEOMETRY,
    FULL_EVENT_FRAMES,
    IR_DISPLAY_RANGES_ENCODED,
    IR_LUT_SHA256,
    TARGET_DISPLAY_SCALE,
    VIL_PALETTE_BOUNDARIES,
    VIL_PALETTE_COLORS,
    VIL_PALETTE_SEARCH_SIDE,
)


_IR_LUT = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
_VIL_COLORS = np.asarray(VIL_PALETTE_COLORS, dtype=np.uint8)
_VIL_BOUNDARIES = np.asarray(VIL_PALETTE_BOUNDARIES, dtype=np.uint8)

if hashlib.sha256(_IR_LUT.tobytes()).hexdigest() != IR_LUT_SHA256:
    raise RuntimeError("Task 434 IR LUT does not match its frozen SHA-256")


def _unmasked_numeric(values: np.ndarray, *, label: str) -> np.ndarray:
    if np.ma.isMaskedArray(values) and np.any(np.ma.getmaskarray(values)):
        raise ValueError(f"{label} contains masked/fill pixels")
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be a numeric array")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains non-finite/fill pixels")
    return array


def map_ir_values(values: np.ndarray, modality: str) -> np.ndarray:
    """Map stored SEVIR IR values to RGB through the frozen grayscale LUT.

    The mapping clips finite values to the modality display interval.  Colder
    pixels map to higher LUT indices (white); warmer pixels map to lower LUT
    indices (black).  Rounding is explicitly ``floor(x + 0.5)`` and therefore
    does not depend on numpy's bankers-rounding behavior.
    """

    if modality not in IR_DISPLAY_RANGES_ENCODED:
        raise ValueError(f"unsupported IR modality: {modality!r}")
    array = _unmasked_numeric(values, label=modality)
    lower, upper = IR_DISPLAY_RANGES_ENCODED[modality]
    clipped = np.clip(array.astype(np.float64), lower, upper)
    scaled = (upper - clipped) * (255.0 / (upper - lower))
    indices = np.floor(scaled + 0.5).astype(np.uint8)
    return np.ascontiguousarray(_IR_LUT[indices])


def map_vil_values(values: np.ndarray) -> np.ndarray:
    """Map encoded VIL values to RGB using the frozen Task 434 palette."""

    array = _unmasked_numeric(values, label="vil")
    if np.any(array < 0) or np.any(array > 255):
        raise ValueError("vil encoded values must be within [0, 255]")
    if np.any(array != np.floor(array)):
        raise ValueError("vil encoded values must be integral")
    encoded = array.astype(np.uint8)
    bins = np.searchsorted(_VIL_BOUNDARIES, encoded, side=VIL_PALETTE_SEARCH_SIDE)
    return np.ascontiguousarray(_VIL_COLORS[bins])


def render_ir_sequence(values: np.ndarray, modality: str) -> np.ndarray:
    """Convert one HxWxT IR tensor to contiguous TxHxWx3 RGB."""

    if modality not in IR_DISPLAY_RANGES_ENCODED:
        raise ValueError(f"unsupported IR modality: {modality!r}")
    expected = (*EXPECTED_GEOMETRY[modality], FULL_EVENT_FRAMES)
    if np.shape(values) != expected:
        raise ValueError(
            f"unexpected {modality} tensor shape: {np.shape(values)} != {expected}"
        )
    rgb = map_ir_values(values, modality)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1, 3))


def render_vil_sequence(values: np.ndarray) -> np.ndarray:
    """Convert one HxWxT VIL tensor to contiguous TxHxWx3 RGB."""

    expected = (*EXPECTED_GEOMETRY["vil"], FULL_EVENT_FRAMES)
    if np.shape(values) != expected:
        raise ValueError(
            f"unexpected vil tensor shape: {np.shape(values)} != {expected}"
        )
    rgb = map_vil_values(values)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1, 3))


def render_vil_display_sequence(values: np.ndarray) -> np.ndarray:
    """Render VIL and repeat each source pixel into one chroma-safe 2x2 block.

    Validation media must remain broadly playable H.264/yuv420p.  Native
    one-pixel palette echoes cannot survive that format's mandatory 2x2 chroma
    subsampling faithfully, even with lossless x264 quantization.  Exact
    nearest-neighbor display scaling aligns every source pixel with a complete
    chroma block without inventing spatial information.
    """

    native = render_vil_sequence(values)
    return np.ascontiguousarray(
        np.repeat(
            np.repeat(native, TARGET_DISPLAY_SCALE, axis=1),
            TARGET_DISPLAY_SCALE,
            axis=2,
        )
    )


def compose_dual_ir_input(ir069: np.ndarray, ir107: np.ndarray) -> np.ndarray:
    """Render, nearest-neighbor upscale, and concatenate the two IR panels."""

    left = render_ir_sequence(ir069, "ir069")
    right = render_ir_sequence(ir107, "ir107")
    left = np.repeat(np.repeat(left, 2, axis=1), 2, axis=2)
    right = np.repeat(np.repeat(right, 2, axis=1), 2, axis=2)
    return np.ascontiguousarray(np.concatenate((left, right), axis=2))
