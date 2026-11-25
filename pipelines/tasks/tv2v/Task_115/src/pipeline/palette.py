from __future__ import annotations

import hashlib

import numpy as np

# Exact prefix from VSPW_480p/visulization.py. The upstream palette continues
# with grayscale entries whose index equals every channel value.
_OFFICIAL_PREFIX = (
    (0, 0, 0),
    (128, 0, 0),
    (0, 128, 0),
    (128, 128, 0),
    (0, 0, 128),
    (128, 0, 128),
    (0, 128, 128),
    (128, 128, 128),
    (64, 0, 0),
    (191, 0, 0),
    (64, 128, 0),
    (191, 128, 0),
    (64, 0, 128),
    (191, 0, 128),
    (64, 128, 128),
    (191, 128, 128),
    (0, 64, 0),
    (128, 64, 0),
    (0, 191, 0),
    (128, 191, 0),
    (0, 64, 128),
    (128, 64, 128),
)

OFFICIAL_PALETTE = np.asarray(
    _OFFICIAL_PREFIX + tuple((value, value, value) for value in range(22, 256)),
    dtype=np.uint8,
)
if OFFICIAL_PALETTE.shape != (256, 3):
    raise RuntimeError("VSPW palette must contain 256 RGB entries")

# The VSPW visualization code excludes label 255 and leaves those pixels black.
# Keep the official direct-index mapping for all other values and make that void
# behavior explicit rather than allowing palette index 255 to render white.
RENDER_PALETTE = OFFICIAL_PALETTE.copy()
RENDER_PALETTE[255] = (0, 0, 0)

OFFICIAL_PALETTE_SHA256 = hashlib.sha256(OFFICIAL_PALETTE.tobytes()).hexdigest()
RENDER_PALETTE_SHA256 = hashlib.sha256(RENDER_PALETTE.tobytes()).hexdigest()


def colorize(labels: np.ndarray) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 2 or values.dtype != np.uint8:
        raise ValueError(f"Expected uint8 indexed mask, got {values.shape} {values.dtype}")
    observed = np.unique(values)
    invalid = observed[(observed > 124) & (observed != 255)]
    if invalid.size:
        raise ValueError(f"Mask contains undocumented VSPW labels: {invalid.tolist()}")
    return RENDER_PALETTE[values]
