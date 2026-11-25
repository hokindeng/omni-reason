"""3-axis rotary position embedding — native PyTorch, Neuron-safe.

Positions are per-token [start, end) patch bounds on 3 axes (time in seconds,
height/width in pixels); RoPE is evaluated at the patch-bound midpoint. Real
arithmetic only (no complex tensors) so the neuronx-cc compiler handles it on
device="neuron".
"""

from __future__ import annotations

import math

import torch

MAX_POS = (20, 2048, 2048)  # RoPE bounds: time (s), height, width (px)


def rope_freqs(
    positions: torch.Tensor,  # (B, 3, T, 2) [start, end) bounds: t in s, h/w in px
    dim: int,                 # attention INNER dim = heads * head_dim
    heads: int,
    max_pos: tuple[int, ...] = MAX_POS,
    theta: float = 10000.0,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin), each (B, H, T, dh/2) with dh = dim // heads. ``dim`` is the
    attention inner dim (``heads * head_dim``, what `apply_rope` rotates), NOT
    the model width. Evaluated at patch-bound midpoints; positions normalised
    to [-1, 1] per axis; per-axis ladder of dim // (2 * 3) geometric
    frequencies in [pi/2, pi*theta/2]; the dim/2 target is front-padded with
    the identity rotation (cos=1, sin=0)."""
    if dim % (2 * heads):
        raise ValueError(
            f"rope_freqs: dim={dim} must be heads*head_dim with an even head_dim "
            f"(heads={heads}); got dim/(2*heads) = {dim / (2 * heads)}")
    mid = positions.float().mean(-1)  # (B, 3, T)
    n_axes = mid.shape[1]
    n_f = dim // (2 * n_axes)
    idx = (math.pi / 2) * theta ** torch.linspace(0, 1, n_f, device=mid.device)
    frac = torch.stack([mid[:, a] / max_pos[a] for a in range(n_axes)], -1)  # (B, T, 3)
    freqs = (idx * (frac.unsqueeze(-1) * 2 - 1)).transpose(-1, -2).flatten(2)  # (B, T, 3*n_f)
    cos, sin = freqs.cos(), freqs.sin()
    pad = dim // 2 - freqs.shape[-1]
    if pad:
        cos = torch.cat([torch.ones_like(cos[..., :pad]), cos], -1)
        sin = torch.cat([torch.zeros_like(sin[..., :pad]), sin], -1)
    shape = (cos.shape[0], cos.shape[1], heads, -1)  # (B, T, H, dh/2)
    return (
        cos.view(shape).transpose(1, 2).to(dtype),
        sin.view(shape).transpose(1, 2).to(dtype),
    )


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, heads: int) -> torch.Tensor:
    """Rotation on (B, T, D) pairing dim i with dim i + dh/2 per head.
    Real arithmetic only (Neuron-safe)."""
    b, t, d = x.shape
    x = x.view(b, t, heads, -1).transpose(1, 2)  # (B, H, T, dh)
    x1, x2 = x.chunk(2, -1)
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
    return out.transpose(1, 2).reshape(b, t, d)
