"""Media -> VAE input tensor.

Regularizes an arbitrary video/image file into one clip ready for
`model.vae.VideoVAE.encode`, choosing the spatial bucket whose aspect ratio is
closest to the source so the rescale distorts as little as possible:

    file -> decode (streamed: only the F needed frames are kept in RAM)
         -> fps-resample -> sample F consecutive frames
         -> pick closest-log-aspect (H, W) bucket
         -> aspect-preserving resize + center crop
         -> normalize [-1, 1] -> (3, F, H, W)

`num_frames` (F) is shared across all spatial buckets; buckets vary only in
(H, W). Time compression 8->1 is the VAE's job, not this module's: we hand the
VAE the full F frames. Constraints: (F-1) % 8 == 0, every bucket H,W % 32 == 0.

Bucket selection + resize: log-aspect distance with an area tie-break, then an
aspect-preserving bicubic resize followed by a center crop.

Decoding uses PyAV (video) + PIL (images), lazily imported (torchvision.io is
ABI-incompatible with the Neuron torch build). A source shorter than the
requested window is padded by FREEZING its last frame, with a warning naming the
file and the counts (never silently).
"""

from __future__ import annotations

import math
import warnings
from typing import Iterable

import torch
import torch.nn.functional as F

VAE_SCALE = (8, 32, 32)
_IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _check_target(num_frames: int, height: int, width: int) -> None:
    if (num_frames - 1) % VAE_SCALE[0] != 0:
        raise ValueError(f"num_frames must satisfy (F-1) % 8 == 0, got {num_frames}")
    if height % VAE_SCALE[1] or width % VAE_SCALE[2]:
        raise ValueError(f"H,W must be divisible by 32, got {height}x{width}")


def pick_bucket(
    media_h: int, media_w: int, buckets: list[tuple[int, int]],
) -> tuple[int, int]:
    """Pick the (H, W) bucket whose aspect ratio is closest to the media's.

    Uses a **log-aspect** distance -- symmetric across W/H and H/W, so "too
    wide" and "too tall" are penalized equally. Ties prefer the larger pixel
    area (more information retained). A degenerate (<= 0) source falls back to
    the first bucket.
    """
    if media_h <= 0 or media_w <= 0:
        return buckets[0]
    media_log_aspect = math.log(media_w / media_h)

    def key(b: tuple[int, int]) -> tuple[float, int]:
        bh, bw = b
        return (abs(media_log_aspect - math.log(bw / bh)), -(bh * bw))

    return min(buckets, key=key)


def _resample_indices(
    src_fps: float, target_fps: float, num_frames: int, start: int,
) -> list[int]:
    """Source frame indices for `num_frames` target-fps frames beginning at
    target-frame `start`. Nearest-frame resampling; non-decreasing, unclamped
    (the source length is not known before decoding -- see `_select_frames`)."""
    return [max(round(i * src_fps / target_fps), 0)
            for i in range(start, start + num_frames)]


def _select_frames(frames: Iterable, idx: list[int], *, path: str = "?") -> list:
    """Walk a frame iterator ONCE, keep only the frames at source positions
    `idx` (non-decreasing, repeats allowed), stop right after the last one. RAM
    holds at most the F kept frames plus the frame being decoded, never the
    whole video. If the source ends before `idx[-1]`, the missing positions are
    filled with the LAST decoded frame (frozen tail) and a warning names the
    file, the frames available and the frames wanted. Returns the frames in
    `idx` order (the caller converts only these to RGB)."""
    want = sorted(set(idx))
    kept: dict[int, object] = {}
    last = None
    n_seen = 0
    for frame in frames:
        pos, n_seen, last = n_seen, n_seen + 1, frame
        if pos == want[len(kept)]:
            kept[pos] = frame
            if len(kept) == len(want):
                break
    if len(kept) < len(want):
        if last is None:
            raise ValueError(f"{path}: no video frames decoded")
        missing = [w for w in want if w not in kept]
        n_frozen = sum(1 for i in idx if i in missing)
        warnings.warn(
            f"{path}: clip too short -- {n_seen} source frames, needed frame "
            f"{want[-1] + 1}; {n_frozen} of {len(idx)} output frames freeze the "
            f"last decoded frame", stacklevel=3)
        for w in missing:
            kept[w] = last
    return [kept[i] for i in idx]


def _resize_and_crop(x: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(F, C, H0, W0) -> (F, C, height, width): aspect-preserving bicubic resize
    that fills the target, then a center crop (new_* >= target_* by
    construction)."""
    _, _, h0, w0 = x.shape
    if w0 / h0 > width / height:                # source wider: scale by height
        nh, nw = height, round(w0 * height / h0)
    else:                                       # source taller/equal: scale by width
        nh, nw = round(h0 * width / w0), width
    x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
    top, left = (nh - height) // 2, (nw - width) // 2
    return x[..., top:top + height, left:left + width]


def _process(frames: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """(F, H0, W0, C) uint8 -> (3, F, H, W) float in [-1, 1]: aspect-preserving
    resize + center crop to (H, W), then normalize."""
    x = frames.permute(0, 3, 1, 2).float()      # (F, C, H0, W0)
    x = _resize_and_crop(x, height, width)
    x = x.clamp(0, 255) / 127.5 - 1.0           # [0,255] -> [-1,1]
    return x.permute(1, 0, 2, 3).contiguous()   # (3, F, H, W)


def load_clip(
    path: str, num_frames: int, buckets: list[tuple[int, int]], *,
    fps: float = 24.0, start: int = 0,
) -> torch.Tensor:
    """Load one (3, F, H, W) clip in [-1, 1], rescaled to the `buckets` entry
    whose aspect ratio is closest to the source. `buckets` is a list of (H, W)
    pairs; `num_frames` (F) is shared across them. A still image is read as a
    static F-frame clip."""
    for bh, bw in buckets:
        _check_target(num_frames, bh, bw)
    from pathlib import Path

    import numpy as np  # noqa: PLC0415

    ext = Path(path).suffix.lower()
    if ext in _IMAGE_EXT:
        # PIL (torchvision is ABI-incompatible with the Neuron torch build).
        from PIL import Image  # noqa: PLC0415

        img = np.asarray(Image.open(path).convert("RGB"))   # (H0, W0, 3) uint8
        h0, w0 = img.shape[0], img.shape[1]
        frames = torch.from_numpy(img)[None].repeat(num_frames, 1, 1, 1)  # (F,H0,W0,3)
    else:
        # PyAV (ffmpeg) — standalone, no torch-ABI dependency like torchvision.io.
        import av  # noqa: PLC0415

        container = av.open(path)
        try:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            src_fps = float(stream.average_rate) if stream.average_rate else fps
            idx = _resample_indices(src_fps, fps, num_frames, start)
            # Streamed: the decoder stops at the last needed frame and only the
            # kept frames are converted to RGB (each distinct frame once).
            picked = _select_frames(container.decode(video=0), idx, path=path)
            rgb = {id(f): f.to_ndarray(format="rgb24") for f in picked}
        finally:
            container.close()
        frames = torch.from_numpy(np.stack([rgb[id(f)] for f in picked]))  # (F,H0,W0,3) uint8
        h0, w0 = frames.shape[1], frames.shape[2]
    height, width = pick_bucket(h0, w0, buckets)
    return _process(frames, height, width)
