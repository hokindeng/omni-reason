"""AdaLN-single — timestep -> per-token modulation bundle.

Holds a `TimestepEmbedding` and maps its output to `n_params` groups of
(shift, scale, gate) modulation vectors — `n_params=9` for the cross-attention
variant (self-attn | FFN | cross-attn). ONE instance is shared across all
blocks; each block adds its own learned offset table. Separating this from the
block keeps the timestep embedder reusable when more streams (e.g. audio) are
added, each with their own AdaLNSingle.

**AdaLN-Zero:** the output projection `self.out` is zero-initialised, so the
modulation bundle is 0 at init. Combined with each block's zero-init
`scale_shift_table`, every (shift, scale, gate) starts at 0 -> every block is an
exact identity and text cross-attention is a day-0 no-op (see `transformer.py`).
A warm start overrides these zeros with trained modulation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .timestep import TimestepEmbedding


class AdaLNSingle(nn.Module):
    """tau (B, T) -> (bundle (B, T, n_params*dim), embedded_timestep (B, T, dim)).

    The bundle carries per-token (shift, scale, gate) for each sublayer
    (n_params=9: self-attn | FFN | cross-attn); `embedded_timestep` feeds the
    model-level output head."""

    def __init__(self, dim: int, n_params: int = 6, timestep_scale: float = 1000.0):
        super().__init__()
        self.emb = TimestepEmbedding(dim, timestep_scale)
        self.out = nn.Linear(dim, n_params * dim)
        # AdaLN-Zero: modulation starts at 0 (see module docstring).
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_emb = self.emb(tau)                    # (B, T, dim)
        bundle = self.out(F.silu(t_emb))         # (B, T, n_params*dim)
        return bundle, t_emb
