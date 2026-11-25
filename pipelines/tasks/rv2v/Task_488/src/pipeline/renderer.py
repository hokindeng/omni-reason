from __future__ import annotations
from functools import lru_cache
from math import isqrt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import load_config

SETTINGS = load_config()
ROWS, COLS = 495, 436
WIDTH, HEIGHT = 1744, 1980
FPS = float(SETTINGS["media"]["fps"])
PALETTE = np.array(SETTINGS["rendering"]["palette"], dtype=np.uint16)
# File direction order is established by HERE release notes, not the conflicting GitHub prose.
DIRECTIONS = ("NE", "SE", "SW", "NW")
POSITIONS = ((0, 2), (2, 2), (2, 0), (0, 0))
BRIGHTNESS = np.array(
    [0] + [64 + isqrt(v * 191 * 191 // 255) for v in range(1, 256)], dtype=np.uint16
)


@lru_cache(maxsize=1)
def legend():
    image = Image.new("RGB", (WIDTH, 132), (16, 20, 28))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=18)
    draw.text(
        (18, 8),
        "TRAFFIC  |  1 frame = 5 minutes  |  brightness = volume  |  color = speed",
        font=font,
        fill=(245, 245, 245),
    )
    draw.text(
        (18, 43), "DIRECTION TILE: NW NE / SW SE", font=small, fill=(220, 225, 235)
    )
    for i, color in enumerate(PALETTE):
        x = 500 + i * 152
        draw.rectangle((x, 43, x + 125, 71), fill=tuple(int(c) for c in color))
        draw.text(
            (x, 77),
            str(i * 32) + "-" + str(i * 32 + 31),
            font=small,
            fill=(230, 230, 230),
        )
    draw.text(
        (18, 103),
        "Speed bins use source uint8 codes (not km/h). Black = zero volume. Source grid: 495 rows x 436 columns.",
        font=small,
        fill=(200, 205, 215),
    )
    return np.asarray(image).copy()


def render(frame):
    if frame.shape != (ROWS, COLS, 8) or frame.dtype != np.uint8:
        raise ValueError("source frame shape/dtype mismatch")
    out = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for k, (r, c) in enumerate(POSITIONS):
        v = frame[..., 2 * k]
        s = frame[..., 2 * k + 1]
        rgb = ((PALETTE[s // 32] * BRIGHTNESS[v, ..., None] + 127) // 255).astype(
            np.uint8
        )
        rgb[v == 0] = 0
        for dy in range(2):
            for dx in range(2):
                out[r + dy : ROWS * 4 : 4, c + dx : COLS * 4 : 4] = rgb
    return out


@lru_cache(maxsize=1)
def reference_bytes():
    """Original fixed legend only; independent of query and future observations."""
    import io
    output = io.BytesIO()
    Image.fromarray(legend()).save(output, format="PNG", optimize=False, compress_level=9)
    return output.getvalue()
