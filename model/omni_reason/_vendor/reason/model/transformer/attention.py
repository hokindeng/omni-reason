"""PyTorch scaled-dot-product attention for the CUDA inference path.

Tensors use (B, H, T, head_dim). An additive or boolean mask is supported;
packed per-query bounds are expanded only when no dense mask is supplied.
"""
from enum import Enum
import torch
import torch.nn.functional as F


class AttentionKind(str, Enum):
    SDPA = "sdpa"


def dense_mask_from_bounds(bounds, seq_len_k: int) -> torch.Tensor:
    """Convert per-query [minimum, maximum) key ranges to a boolean mask."""
    bmin, bmax = bounds
    j = torch.arange(seq_len_k, device=bmin.device)
    return ((j >= bmin.unsqueeze(-1)) & (j < bmax.unsqueeze(-1))).unsqueeze(1)


def sdpa_attention(q, k, v, mask=None, causal=False, bounds=None):
    """Apply SDPA, materializing packed bounds when a mask is not supplied."""
    if mask is None and bounds is not None:
        mask = dense_mask_from_bounds(bounds, k.shape[2])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)


ATTENTION_BACKENDS = {AttentionKind.SDPA: sdpa_attention}


def resolve_attention(kind: AttentionKind | str = AttentionKind.SDPA):
    """Return the supported attention implementation."""
    return ATTENTION_BACKENDS[AttentionKind(kind)]
