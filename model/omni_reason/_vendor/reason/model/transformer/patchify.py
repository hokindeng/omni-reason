"""Latent grid <-> token sequence, and per-token patch coordinates.

VAE latent is (B, C, F, H, W); patch size is 1 on every axis (patchify is a
pure reshape, no parameters). Token order is (f, h, w) row-major, width fastest
-- the order `patch_coords` and the RoPE positions assume.
"""

from __future__ import annotations

import torch
from einops import rearrange

VAE_SCALE = (8, 32, 32)  # VAE downsample per latent unit: time, height, width


def patchify(latent: torch.Tensor) -> torch.Tensor:
    """(B, C, F, H, W) -> (B, T, C), T = F*H*W."""
    return rearrange(latent, "b c f h w -> b (f h w) c")


def unpatchify(tokens: torch.Tensor, f: int, h: int, w: int) -> torch.Tensor:
    """(B, T, C) -> (B, C, F, H, W)."""
    return rearrange(tokens, "b (f h w) c -> b c f h w", f=f, h=h, w=w)


def patch_coords(
    f: int, h: int, w: int, batch: int = 1,
    scale: tuple[int, int, int] = VAE_SCALE, fps: float = 24.0,
    device=None, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Per-token [start, end) bounds, (B, 3, T, 2). Latent grid indices are
    scaled to pixel space by the VAE factors; the time axis gets the causal
    first-frame fix, then is divided by fps to seconds (h/w stay in pixels).
    This is the `positions` tensor `rope_freqs` consumes."""
    g = torch.meshgrid(
        torch.arange(f, device=device), torch.arange(h, device=device),
        torch.arange(w, device=device), indexing="ij",
    )
    start = torch.stack(g).flatten(1).to(dtype)          # (3, T)
    bounds = torch.stack([start, start + 1], -1)         # (3, T, 2)
    s = torch.tensor(scale, device=device, dtype=dtype).view(3, 1, 1)
    px = bounds * s
    px[0] = (px[0] + 1 - scale[0]).clamp(min=0) / fps     # causal fix + seconds
    return px.unsqueeze(0).expand(batch, -1, -1, -1)
