"""Tensor parallel for `VideoDiT` — DTensor Colwise/Rowwise per block.

Shards each block's attention + FFN weights across the ``tp`` mesh axis
(Megatron-style): Q/K/V/FFN-up are column-parallel (split output = heads/hidden),
out-proj/FFN-down are row-parallel (split input, all-reduce after). qk-norm
becomes TP-aware (all-reduce for global RMS over the sharded inner dim), and each
rank keeps ``heads // tp`` heads.

TP=2 reproduces the non-parallel forward (max|Δ|≈2e-7, fp32) and degree-1
reduces bit-exactly. The RoPE hook is live
in `VideoDiT.forward`: after `pe = rope_freqs(positions, heads*head_dim, self.heads)`
(full head count — `VideoDiT.heads` is left unpatched so the full-head grid is built),
it calls `slice_rope_for_tp(pe, self._tp_rank, self._tp_world)` (set by
`parallelize_videodit`). `patch_attn_heads` sets `heads//tp` on the attention
modules only. The spectrum is partitioned across heads, so per-rank slicing = the
full grid sliced on H — NOT `rope_freqs` recomputed with fewer heads.

The plan targets `VideoDiT`'s module names (`blocks.{i}`, `attn`/`attn2`,
`ff.0/ff.2`, plain `to_out` — not a `to_out.0` Sequential).
"""

from __future__ import annotations

import logging

import torch
from torch import nn

logger = logging.getLogger("omni_reason.parallel.tp")

ATTN_NAMES = ("attn", "attn2")  # VideoBlock self-attn + text cross-attn


def parallelize_videodit(model: nn.Module, tp_mesh) -> int:
    """Apply the Colwise/Rowwise TP plan to every ``blocks.{i}`` of a VideoDiT.

    Also swaps qk-norms for ``TPRMSNorm`` and patches per-module head counts to
    ``heads // tp``. Returns the number of blocks parallelized. Call
    ``slice_rope_for_tp`` in the forward (see the module docstring).
    """
    from torch.distributed.tensor.parallel import (  # noqa: PLC0415
        ColwiseParallel,
        RowwiseParallel,
        parallelize_module,
    )

    plan = {}
    for a in ATTN_NAMES:
        plan[f"{a}.to_q"] = ColwiseParallel()
        plan[f"{a}.to_k"] = ColwiseParallel()
        plan[f"{a}.to_v"] = ColwiseParallel()
        plan[f"{a}.to_gate_logits"] = ColwiseParallel()   # per-head gate: shard the heads output
        plan[f"{a}.to_out"] = RowwiseParallel()
    plan["ff.0"] = ColwiseParallel()   # FFN up (ff = Sequential[Linear,GELU,Linear])
    plan["ff.2"] = RowwiseParallel()   # FFN down

    world = tp_mesh.size()
    heads = getattr(model, "heads", None)
    if heads is not None and heads % world:
        raise ValueError(f"VideoDiT.heads={heads} is not divisible by tp={world}; "
                         "each TP rank must hold a whole number of heads")
    n = 0
    for name, block in model.named_modules():
        if name.startswith("blocks.") and name.count(".") == 1:
            parallelize_module(block, tp_mesh, plan)
            n += 1
    replace_qk_norms_with_tp(model, tp_mesh)
    patch_attn_heads(model, tp_mesh.size())
    # Record TP context so VideoDiT.forward slices the RoPE grid per rank.
    model._tp_rank = tp_mesh.get_local_rank()
    model._tp_world = tp_mesh.size()
    return n


def load_weights_sharded(model, path, tp_mesh, *, device="neuron",
                         dtype=torch.bfloat16):
    """Materialize a **meta-initialized, TP-sharded** VideoDiT from a full
    safetensors checkpoint — each rank keeps only ITS shard on-device and never
    holds the full model in host RAM.

    Flow: `VideoDiT(...)` on `torch.device("meta")` → `parallelize_videodit`
    (params become meta DTensors / meta TPRMSNorm gains) → this. Reads the file
    one tensor at a time (≤~200 MB transient in host RAM), takes this rank's
    slice per the DTensor placement (`Shard(d)` → `narrow`, `Replicate`/plain →
    full), moves it to the core, and replaces the meta param. Params absent from
    the checkpoint (`structural.*` — the init-only keys with no source) are
    zero-materialized. (The text path has no in-DiT projection: attn2 consumes
    the refined connector context directly.)
    """
    from omni_reason.weights import safe_open
    from torch.distributed.tensor import DTensor, Shard  # noqa: PLC0415

    r, W = tp_mesh.get_local_rank(), tp_mesh.size()
    # The ONLY plain params that may legitimately differ in shape from the
    # checkpoint are the manually TP-sharded TPRMSNorm gains (full_dim // W per
    # rank). Anything else that mismatches is the wrong checkpoint for this
    # model/layout and must be refused, not silently sliced.
    gain_ids = {id(m.weight) for m in model.modules() if isinstance(m, TPRMSNorm)}

    def _set(dotted, val):
        *parents, leaf = dotted.split(".")
        m = model
        for p in parents:
            m = getattr(m, p)
        setattr(m, leaf, nn.Parameter(val, requires_grad=False))

    stats = {"shard": 0, "replicated": 0, "zero_init": 0}
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for name, p in list(model.named_parameters()):
            is_dt = isinstance(p, DTensor)
            if name not in keys:                       # init-only param (not in ckpt)
                shp = tuple(p.to_local().shape) if is_dt else tuple(p.shape)
                loc = torch.zeros(shp, dtype=dtype, device=device)
                _set(name, DTensor.from_local(loc, tp_mesh, p.placements,
                                              run_check=False) if is_dt else loc)
                stats["zero_init"] += 1
                continue
            full = f.get_tensor(name)                  # one tensor in host RAM
            if is_dt:
                if tuple(p.shape) != tuple(full.shape):   # DTensor.shape is GLOBAL
                    raise ValueError(
                        f"{name}: checkpoint tensor {tuple(full.shape)} does not "
                        f"match the model's {tuple(p.shape)} — wrong checkpoint "
                        "for this model config")
                pl = p.placements[0]
                if isinstance(pl, Shard):
                    if full.shape[pl.dim] % W:
                        raise ValueError(
                            f"{name}: dim {pl.dim} of {tuple(full.shape)} is not "
                            f"divisible by tp={W}")
                    step = full.shape[pl.dim] // W
                    loc = full.narrow(pl.dim, r * step, step)
                    stats["shard"] += 1
                else:                                  # Replicate
                    loc = full
                    stats["replicated"] += 1
                loc = loc.to(dtype).to(device).contiguous()
                _set(name, DTensor.from_local(loc, tp_mesh, p.placements,
                                              run_check=False))
            elif id(p) in gain_ids:                    # TPRMSNorm gain: manual shard
                if tuple(full.shape) != (p.shape[0] * W,):
                    raise ValueError(
                        f"{name}: TPRMSNorm gain in checkpoint is {tuple(full.shape)}, "
                        f"expected ({p.shape[0] * W},) = tp {W} x local {tuple(p.shape)}")
                val = full.narrow(0, r * p.shape[0], p.shape[0])
                stats["shard"] += 1
                _set(name, val.to(dtype).to(device).contiguous())
            else:                                      # plain replicated param
                if tuple(p.shape) != tuple(full.shape):
                    raise ValueError(
                        f"{name}: checkpoint tensor {tuple(full.shape)} does not "
                        f"match the model's {tuple(p.shape)} — wrong checkpoint "
                        "for this model config (refusing to slice it)")
                stats["replicated"] += 1
                _set(name, full.to(dtype).to(device).contiguous())
            del full
    return stats


class TPRMSNorm(nn.Module):
    """RMSNorm over a last-dim that is TP-sharded: all-reduce the sum-of-squares
    for the GLOBAL RMS, so it matches the un-sharded norm exactly. Drop-in for
    the ``nn.RMSNorm(inner)`` on ``attn/attn2.q_norm/k_norm``."""

    def __init__(self, full_dim: int, eps: float, world: int, tp_mesh):
        super().__init__()
        if full_dim % world != 0:
            raise ValueError(f"full_dim {full_dim} not divisible by tp world {world}")
        self.full_dim = full_dim
        self.eps = eps
        self.mesh = tp_mesh
        self.weight = nn.Parameter(torch.empty(full_dim // world))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # DIFFERENTIABLE cross-rank sum-of-squares via the FUNCTIONAL collective.
        # Why this one: a raw `dist.all_reduce` has no autograd rule (the
        # original ~3-5% dL/dx error), and an `autograd.Function` wrapping it
        # fixes eager but the Neuron compiler cannot trace a collective inside
        # `Function.backward`, so under per-block `compile_blocks` it silently
        # drops the backward again. `_functional_collectives.all_reduce` is the
        # form the compiler traces (compiled dL/dx err 7e-7 at tp=4 on device),
        # and on torch >= 2.10 it also carries a registered adjoint
        # (`all_reduce_backward` = all_reduce of the grad) — the correct one
        # here because the downstream `to_out` is Rowwise-partitioned — so the
        # EAGER backward is exact too (verified dL/dx parity vs `F.rms_norm` on
        # 2.11; the CPU TP=2 parity check in the README relies on it).
        from torch.distributed._functional_collectives import (  # noqa: PLC0415
            all_reduce as _fc_all_reduce,
        )
        local_ssq = (x.float() ** 2).sum(dim=-1, keepdim=True)
        full_ssq = _fc_all_reduce(local_ssq, "sum", self.mesh.get_group())
        rstd = torch.rsqrt(full_ssq / self.full_dim + self.eps).to(x.dtype)
        return x * rstd * self.weight


def replace_qk_norms_with_tp(model: nn.Module, tp_mesh) -> int:
    """Replace ``attn/attn2.{q_norm,k_norm}`` with ``TPRMSNorm``, sharding the
    existing full-dim gain to this rank's slice (the gain is already materialized
    at this point; ``load_weights_sharded`` handles the meta-device path).
    """
    world = tp_mesh.size()
    r = tp_mesh.get_local_rank()
    n = 0
    for name, block in model.named_modules():
        if not (name.startswith("blocks.") and name.count(".") == 1):
            continue
        for a in ATTN_NAMES:
            attn = getattr(block, a, None)
            if attn is None:
                continue
            for nn_name in ("q_norm", "k_norm"):
                norm = getattr(attn, nn_name, None)
                if norm is None or not hasattr(norm, "normalized_shape"):
                    continue
                ns = norm.normalized_shape
                full_dim = ns[0] if hasattr(ns, "__len__") else ns
                new = TPRMSNorm(full_dim, getattr(norm, "eps", 1e-6), world, tp_mesh)
                shard = full_dim // world
                w = norm.weight.detach()
                new.weight = nn.Parameter(w[r * shard:(r + 1) * shard].clone(),
                                          requires_grad=norm.weight.requires_grad)
                setattr(attn, nn_name, new)
                n += 1
    return n


def patch_attn_heads(model: nn.Module, world: int) -> int:
    """Set ``mod.heads //= world`` on every attention module (Attention/
    CrossAttention). Leaves ``VideoDiT.heads`` untouched so ``rope_freqs`` still
    builds the FULL-head frequency grid (see ``slice_rope_for_tp``). Raises when
    a module's head count is not divisible by ``world`` (its weights are already
    sharded by then; skipping it silently would crash later in the forward)."""
    n = 0
    for name, mod in model.named_modules():
        if type(mod).__name__ in ("Attention", "CrossAttention") and hasattr(mod, "heads"):
            if mod.heads % world:
                raise ValueError(f"{name}.heads={mod.heads} is not divisible by tp={world}")
            mod.heads //= world
            n += 1
    return n


def slice_rope_for_tp(pe: tuple[torch.Tensor, torch.Tensor], tp_rank: int,
                      tp_world: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice full-head ``(cos, sin)`` (each ``(B, H, T, dh/2)``) to this rank's
    ``H // tp`` heads. Call in ``VideoDiT.forward`` after ``rope_freqs`` and
    before the block loop when TP is active (module docstring, point 1)."""
    cos, sin = pe
    h = cos.shape[1]
    if h % tp_world != 0:
        raise ValueError(f"head count {h} not divisible by tp world {tp_world}")
    hpr = h // tp_world
    sl = slice(tp_rank * hpr, (tp_rank + 1) * hpr)
    # Materialize the transposed head slice once. Otherwise the compiled block
    # can copy strided inputs on every forward and checkpoint recomputation.
    return cos[:, sl].contiguous(), sin[:, sl].contiguous()


__all__ = [
    "parallelize_videodit", "load_weights_sharded", "TPRMSNorm",
    "replace_qk_norms_with_tp", "patch_attn_heads", "slice_rope_for_tp",
    "ATTN_NAMES",
]
