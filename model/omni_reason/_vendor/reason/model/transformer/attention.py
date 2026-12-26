"""PyTorch scaled-dot-product attention for the CUDA / Ascend NPU inference paths.

Tensors use (B, H, T, head_dim). An additive or boolean mask is supported;
packed per-query bounds are expanded only when no dense mask is supplied.

On Ascend 910B3 with the deployment driver, the native SDPA no-mask and
boolean-mask paths can fail with 507057/507015, while the additive-mask path
works.  On NPU we therefore materialise boolean/bounds masks as additive masks
(0 for attend, -1e4 for masked) and pass a cached additive mask to SDPA.
"""
from collections import OrderedDict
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


_NPU_MASK_CACHE = OrderedDict()
_NPU_MASK_CACHE_MAX = 8
_NPU_MASK_VALUE = -1e4


def _cache_get(key, sources):
    entry = _NPU_MASK_CACHE.get(key)
    if entry is None:
        return None
    old_sources, tensor = entry
    if len(old_sources) != len(sources) or any(a is not b for a, b in zip(old_sources, sources)):
        return None
    _NPU_MASK_CACHE.move_to_end(key)
    return tensor


def _cache_put(key, sources, tensor):
    _NPU_MASK_CACHE[key] = (sources, tensor)
    _NPU_MASK_CACHE.move_to_end(key)
    while len(_NPU_MASK_CACHE) > _NPU_MASK_CACHE_MAX:
        _NPU_MASK_CACHE.popitem(last=False)


def _npu_additive_mask(mask, dtype, device, *, source=None, shape=None, seq_len=None):
    """Return a cached additive mask on ``device`` with ``dtype``."""
    if source is not None:
        key = ("source", id(source), tuple(source.shape), str(device), str(dtype))
    else:
        key = ("zero", dtype, device, shape)
    cached = _cache_get(key, (source,) if source is not None else ())
    if cached is not None:
        return cached
    if source is not None:
        src = source.to(device=device)
        if src.dtype == torch.bool:
            additive = torch.zeros(src.shape, dtype=dtype, device=device)
            additive.masked_fill_(~src, _NPU_MASK_VALUE)
        else:
            additive = src.to(dtype=dtype)
    else:
        additive = torch.zeros(shape, dtype=dtype, device=device)
    _cache_put(key, (source,) if source is not None else (), additive)
    return additive


def _npu_bounds_mask(bounds, seq_len_k, dtype, device):
    bmin, bmax = bounds
    key = ("bounds", id(bmin), id(bmax), tuple(bmin.shape), tuple(bmax.shape), seq_len_k, str(device), str(dtype))
    cached = _cache_get(key, (bmin, bmax))
    if cached is not None:
        return cached
    bool_mask = dense_mask_from_bounds(bounds, seq_len_k).to(device=device)
    additive = torch.zeros(bool_mask.shape, dtype=dtype, device=device)
    additive.masked_fill_(~bool_mask, _NPU_MASK_VALUE)
    _cache_put(key, (bmin, bmax), additive)
    return additive


def _npu_attention(q, k, v, mask=None, causal=False, bounds=None):
    if q.device.type != "npu":
        return None
    if causal:
        # The released Omni-Reason model does not request causal attention.
        # Keep the original native call for callers that do.
        return F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
    if mask is not None:
        additive = _npu_additive_mask(mask, q.dtype, q.device, source=mask)
    elif bounds is not None:
        additive = _npu_bounds_mask(bounds, k.shape[2], q.dtype, q.device)
    else:
        additive = _npu_additive_mask(
            None, q.dtype, q.device, shape=(q.shape[0], 1, 1, k.shape[2]),
        )
    return F.scaled_dot_product_attention(q, k, v, attn_mask=additive, is_causal=False)


def sdpa_attention(q, k, v, mask=None, causal=False, bounds=None):
    """Apply SDPA, materializing packed bounds when a mask is not supplied."""
    npu_result = _npu_attention(q, k, v, mask=mask, causal=causal, bounds=bounds)
    if npu_result is not None:
        return npu_result
    if mask is None and bounds is not None:
        mask = dense_mask_from_bounds(bounds, k.shape[2])
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)


ATTENTION_BACKENDS = {AttentionKind.SDPA: sdpa_attention}


def resolve_attention(kind: AttentionKind | str = AttentionKind.SDPA):
    """Return the supported attention implementation."""
    return ATTENTION_BACKENDS[AttentionKind(kind)]
