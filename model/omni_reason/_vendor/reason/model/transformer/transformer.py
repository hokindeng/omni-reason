"""Video diffusion transformer block — native PyTorch, text-conditioned.

Design: per-token adaptive normalization driven by a shared timestep embedder,
full-inner-dim QK RMSNorm (before the head split), 3-axis rotary position
embedding (`rope.py`) over [start, end) patch-bound midpoints, gelu-tanh FFN.
Each block additionally has a **text cross-attention** sublayer between
self-attention and the FFN: Q from the video tokens, K/V from the refined text
context (the text connector's output, see `model/text_refine.py`). The
self/cross attention calculation is delegated to a backend from
`attention.py` (PyTorch scaled-dot-product attention).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .adaln import AdaLNSingle
from .attention import AttentionKind, resolve_attention
from .rope import apply_rope, rope_freqs

__all__ = [
    "AdaLNSingle", "Attention", "CrossAttention", "VideoBlock",
    "rms", "apply_rope", "rope_freqs",
]


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), eps=eps)


def _apply_head_gate(o: torch.Tensor, x: torch.Tensor, to_gate_logits, heads: int):
    """Per-head attention gate: scale the attention output
    (B,T,H*D) by ``2*sigmoid(to_gate_logits(x))`` broadcast over head_dim, where
    ``x`` is the attention input. Applied BEFORE ``to_out``. ``heads`` is the
    per-rank head count (patched under TP), so this is TP-safe when
    ``to_gate_logits`` is Colwise-sharded on its head output."""
    b, t, _ = o.shape
    g = 2.0 * torch.sigmoid(to_gate_logits(x))               # (B, T, H)
    return (o.view(b, t, heads, -1) * g.unsqueeze(-1)).reshape(b, t, -1)


# --------------------------------------------------------------- Attention
class Attention(nn.Module):
    """Self-attention: biased QKV projections; learnable RMSNorm on q/k over
    the FULL inner dim before the head split (the normalisation STATISTIC is
    shared across heads; the gain is per-channel over `inner`); RoPE. The
    score/softmax/output calculation is delegated to a backend from
    `attention.py` (PyTorch scaled-dot-product attention)."""

    def __init__(self, dim: int, heads: int = 32, head_dim: int = 128,
                 eps: float = 1e-6, backend: AttentionKind | str = AttentionKind.SDPA):
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.to_q = nn.Linear(dim, inner)
        self.to_k = nn.Linear(dim, inner)
        self.to_v = nn.Linear(dim, inner)
        self.q_norm = nn.RMSNorm(inner, eps=eps)
        self.k_norm = nn.RMSNorm(inner, eps=eps)
        self.to_out = nn.Linear(inner, dim)
        # Per-head attention gate: 2*sigmoid; zero-init -> gate
        # == 1 (neutral) from scratch, overridden by a warm start.
        self.to_gate_logits = nn.Linear(dim, heads, bias=True)
        nn.init.zeros_(self.to_gate_logits.weight)
        nn.init.zeros_(self.to_gate_logits.bias)
        self.attend = resolve_attention(backend)

    def forward(self, x, pe=None, mask=None, bounds=None):
        # mask: bool (True = attend; what data/packing emits) or additive float,
        # broadcastable to (B, 1, T, T); None = full.
        # bounds: (bound_min, bound_max) (B, T) per-query contiguous KV ranges —
        # the contiguous key ranges of the packed mask (see attention.py).
        q = self.q_norm(self.to_q(x))
        k = self.k_norm(self.to_k(x))
        v = self.to_v(x)
        if pe is not None:
            q, k = apply_rope(q, *pe, self.heads), apply_rope(k, *pe, self.heads)
        b, t, _ = q.shape
        q, k, v = (u.view(b, t, self.heads, -1).transpose(1, 2) for u in (q, k, v))
        o = self.attend(q, k, v, mask=mask, bounds=bounds)
        o = o.transpose(1, 2).reshape(b, t, -1)                 # (B, T, H*D)
        o = _apply_head_gate(o, x, self.to_gate_logits, self.heads)
        return self.to_out(o)


# ----------------------------------------------------------- Cross-attention
class CrossAttention(nn.Module):
    """Text cross-attention: Q from the video tokens `x`, K/V from the text
    `context` at `context_dim` (to_k/to_v read caption_dim directly — there is
    no separate caption projection).  Learnable RMSNorm on q/k over the FULL
    inner dim before the head split (as in self-attention), but **no RoPE** —
    the text context has no spatial position, so applying rotary to Q only
    would be meaningless
    (cross-attention runs with pe=None).  The score/softmax/output
    calculation is delegated to the SDPA backend, which supports the additive
    text-padding mask."""

    def __init__(self, dim: int, context_dim: int, heads: int = 32,
                 head_dim: int = 128, eps: float = 1e-6,
                 backend: AttentionKind | str = AttentionKind.SDPA):
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.to_q = nn.Linear(dim, inner)
        self.to_k = nn.Linear(context_dim, inner)
        self.to_v = nn.Linear(context_dim, inner)
        self.q_norm = nn.RMSNorm(inner, eps=eps)
        self.k_norm = nn.RMSNorm(inner, eps=eps)
        self.to_out = nn.Linear(inner, dim)
        # Per-head gate from the video query input (attn2 is gated like attn).
        self.to_gate_logits = nn.Linear(dim, heads, bias=True)
        nn.init.zeros_(self.to_gate_logits.weight)
        nn.init.zeros_(self.to_gate_logits.bias)
        self.attend = resolve_attention(backend)

    def forward(self, x, context, mask=None):
        # x (B, Tq, D); context (B, Tk, D_ctx); mask: additive bias
        # broadcastable to (B, 1, Tq, Tk), or None = attend all text tokens.
        q = self.q_norm(self.to_q(x))
        k = self.k_norm(self.to_k(context))
        v = self.to_v(context)
        b, tq, _ = q.shape
        tk = context.shape[1]
        q = q.view(b, tq, self.heads, -1).transpose(1, 2)
        k = k.view(b, tk, self.heads, -1).transpose(1, 2)
        v = v.view(b, tk, self.heads, -1).transpose(1, 2)
        o = self.attend(q, k, v, mask=mask)
        o = o.transpose(1, 2).reshape(b, tq, -1)                 # (B, Tq, H*D)
        o = _apply_head_gate(o, x, self.to_gate_logits, self.heads)
        return self.to_out(o)


# -------------------------------------------------------------------- Block
class VideoBlock(nn.Module):
    """One text-conditioned video transformer block:

        AdaZero -> self-attn (RoPE)         -> gated residual   # AdaLN slot 0:3
        AdaZero -> cross-attn(text_context) -> gated residual   # AdaLN slot 6:9
        AdaZero -> gelu-tanh FFN            -> gated residual    # AdaLN slot 3:6

    All three sublayers — self-attention, text cross-attention, and the FFN —
    are AdaLN-modulated: each reads its own (shift, scale, gate) from the shared
    per-token timestep bundle plus this block's learned offset table (9 rows =
    3 sublayers x 3).  Cross-attention is a first-class AdaLN sublayer
    (timestep-conditioned per-token shift/scale/gate) rather than a
    separately-gated add-on.  When ``context is None``
    (CFG-unconditioned batches) the cross-attention sublayer is skipped.

    **AdaLN-Zero init:** ``scale_shift_table`` (here) and ``adaln.out`` (shared)
    start at zero, so every (shift, scale, gate) is 0 at init → every block is an
    exact identity and the text channel is a day-0 no-op.  This is the standard
    DiT-Zero start; the gate=0 start comes for free from the shared AdaLN gate.
    A warm start overrides the zeros with trained modulation.

    AdaZero(x; s, b) = rms(x) * (1 + s) + b; (shift, scale, gate) are per-token:
    this block's learned table row + the shared AdaLN bundle."""

    def __init__(self, dim: int = 4096, heads: int = 32, head_dim: int = 128,
                 ffn_mult: int = 4, eps: float = 1e-6,
                 backend: AttentionKind | str = AttentionKind.SDPA,
                 context_dim: int = 4096):
        super().__init__()
        self.eps = eps
        self.dim = dim
        self.attn = Attention(dim, heads, head_dim, eps, backend=backend)
        # Cross-attention is masked (text padding) -> always SDPA, regardless of
        # the self-attention backend.
        self.attn2 = CrossAttention(dim, context_dim, heads, head_dim, eps,
                                    backend=AttentionKind.SDPA)
        self.ff = nn.Sequential(
            nn.Linear(dim, ffn_mult * dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_mult * dim, dim),
        )
        # 9 rows = per-token (shift, scale, gate) for self-attn | FFN | cross-attn
        # (slots 0:3 self, 3:6 FFN, 6:9 cross).
        # AdaLN-Zero: start at zero (with adaln.out=0) so every block is an exact
        # identity at init and the text channel is a day-0 no-op.
        self.scale_shift_table = nn.Parameter(torch.zeros(9, dim))
        # KV-side cross-attention modulation (`prompt_scale_shift_table`): the
        # text context is affine-modulated (shift/scale) before attn2.to_k/to_v,
        # driven by a shared prompt-AdaLN embedder of sigma (see model.py). attn2's
        # to_k/to_v were TRAINED on this modulated context. 2 rows = (shift, scale).
        # Zero-init -> identity at native init (warm start overrides).
        self.prompt_scale_shift_table = nn.Parameter(torch.zeros(2, context_dim))
        self.context_dim = context_dim

    def _ada(self, ada: torch.Tensor, sl: slice):
        if ada.dim() == 4:                       # "split" layout: (9, B, T, D), contiguous rows
            return tuple(self.scale_shift_table[i] + ada[i] for i in range(sl.start, sl.stop))
        b, t, _ = ada.shape                      # "packed" layout: (B, T, 9*D)
        n = self.scale_shift_table.shape[0]
        vals = self.scale_shift_table[sl] + ada.view(b, t, n, -1)[:, :, sl]
        return vals.unbind(2)  # each (B, T, D); T=1 broadcasts

    def forward(self, x, ada, pe, mask=None, context=None, context_mask=None,
                bounds=None, prompt_ada=None):
        """x (B,T,D) post-patchify tokens; ada (B,T,9*D) AdaLN bundle;
        pe = (cos, sin) from rope_freqs; mask: bool/additive self-attention
        mask (see Attention.forward); context (B,Tk,Dctx) text context (consumed
        at caption_dim, no projection) and context_mask its additive
        cross-attention bias (both None on CFG-unconditioned batches ->
        cross-attention sublayer skipped); bounds:
        (bound_min, bound_max) per-query KV ranges for the self-attention
        (contiguous key ranges, rendered densely by SDPA)."""
        shift, scale, gate = self._ada(ada, slice(0, 3))            # self-attn
        x = x + gate * self.attn(rms(x, self.eps) * (1 + scale) + shift,
                                 pe=pe, mask=mask, bounds=bounds)
        if context is not None:
            shift, scale, gate = self._ada(ada, slice(6, 9))        # cross-attn query
            # KV-side modulation: affine-modulate the text context before to_k/to_v
            # (the cross-attention AdaLN). prompt_ada = prompt_adaln(sigma),
            # (B, 1, 2*context_dim); with the per-block prompt_scale_shift_table it gives
            # (shift_kv, scale_kv). None -> raw context (day-0 / no prompt-AdaLN).
            if prompt_ada is not None:
                b = context.shape[0]
                kv_shift, kv_scale = (
                    self.prompt_scale_shift_table[None, None]
                    + prompt_ada.view(b, -1, 2, self.context_dim)).unbind(2)
                ctx = context * (1 + kv_scale) + kv_shift
            else:
                ctx = context
            x = x + gate * self.attn2(
                rms(x, self.eps) * (1 + scale) + shift, ctx, mask=context_mask)
        shift, scale, gate = self._ada(ada, slice(3, 6))            # FFN
        x = x + gate * self.ff(rms(x, self.eps) * (1 + scale) + shift)
        return x
