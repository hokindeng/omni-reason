"""Timestep (noise-level) embedding — scalar sigma -> D-dim vector.

Per-token by construction: input is (B, T) (or (B,)); every element is embedded
independently (sinusoid + MLP, shared weights) — no cross-token mixing. A
reusable component: each modality/stream (video, later audio, ...) instantiates
its own with its own dim. Consumed by `adaln.py`.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class TimestepEmbedding(nn.Module):
    """sigma (B, T) or (B,) -> embedded timestep (..., dim).

    Sinusoidal frequency embedding (cos-first, DDPM convention) followed
    by a 2-layer MLP. `timestep_scale` is a scalar multiplier applied to the
    timestep before the sinusoid; `freq_dim` is the intermediate sinusoid width."""

    def __init__(self, dim: int, timestep_scale: float = 1000.0, freq_dim: int = 256):
        super().__init__()
        self.timestep_scale = timestep_scale
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        t = tau.flatten().float() * self.timestep_scale
        w = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        e = t[:, None] * w
        e = torch.cat([e.cos(), e.sin()], -1)          # cos-first (flip_sin_to_cos)
        emb = self.mlp(e.to(self.mlp[0].weight.dtype))
        return emb.view(*tau.shape, -1)                # (..., dim)
