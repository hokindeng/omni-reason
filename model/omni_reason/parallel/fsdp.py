"""FSDP2 (`torch.distributed.fsdp.fully_shard`) — full-parameter training-shard.

Shards params + grads + AdamW optimizer state over the data-parallel (``dp``)
mesh axis, so full-parameter training fits HBM: a 12L 3.38B DiT does not fit one
48 GB core under training (params + grads + Adam m/v ≈ 16× the parameter
bytes); sharding over dp closes that.

Model-agnostic: it wraps ``VideoDiT.blocks`` (the transformer ModuleList) then
the whole model. Composes with TP (weights, tp.py) and SP (activations, sp.py)
into the 3D ``TP × SP × FSDP`` mesh from ``parallel.mesh.build_mesh``.

Sharding-only, so the caller controls order: shard → ``.to(device)`` → (under
FSDP2) per-block ``torch.compile(backend="neuron")`` (whole-forward compile NaNs
under FSDP2 on Neuron — per-block only).
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger("omni_reason.parallel.fsdp")


def configure_fsdp_prefetch(model: torch.nn.Module, *, forward_prefetch: int = 0, backward_prefetch: int = 0,
                            blocks_attr: str = "blocks") -> dict[str, int]:
    """FSDP2 explicit prefetch on the block units (after ``apply_fsdp2``): block ``i`` issues the all-gathers of
    blocks ``i+1..i+N`` with its own in forward, and of the N previous blocks in backward order."""
    blocks = list(getattr(model, blocks_attr, []))
    done = {"forward_prefetch": 0, "backward_prefetch": 0}
    if forward_prefetch > 0:
        for i, b in enumerate(blocks):
            nxt = blocks[i + 1 : i + 1 + forward_prefetch]
            if nxt:
                b.set_modules_to_forward_prefetch(nxt)
                done["forward_prefetch"] += 1
    if backward_prefetch > 0:
        for i, b in enumerate(blocks):
            prv = list(reversed(blocks[max(0, i - backward_prefetch) : i]))
            if prv:
                b.set_modules_to_backward_prefetch(prv)
                done["backward_prefetch"] += 1
    return done


def load_weights_fsdp_sharded(model: torch.nn.Module, path: str, tp_mesh=None, *,
                              dtype: torch.dtype = torch.float32) -> dict[str, int]:
    """Fill an FSDP2-sharded (and optionally TP-parallelized) model that was built on the meta
    device and materialized with ``model.to_empty(device=...)`` — each rank reads the full
    safetensors one tensor at a time on the HOST and copies ONLY its own (dp, tp) shard to the
    core, so peak device memory is the sharded size (13.12B / 64 ranks ≈ 0.8 GB fp32), not the
    whole TP slice (which is what ``parallel.tp.load_weights_sharded`` materializes BEFORE
    ``fully_shard`` — 13 GB at TP4, 26 GB at TP2 → OOM on a 24 GB LNC2 core).

    Flow in cli._build_model: meta ``VideoDiT`` → ``parallelize_videodit`` → ``apply_fsdp2`` (on
    meta) → ``model.to_empty(device)`` → this. Every parameter is then a DTensor whose
    placements are ``(Shard(0) over dp[, Shard(d) | Replicate over tp])``; the local slice is
    resolved with torch's own ``compute_local_shape_and_global_offset`` (the same chunking
    FSDP2 used), so it is exact for uneven dim-0 chunks too. TPRMSNorm gains are plain tensors
    that ``load_weights_sharded`` narrows by TP rank by hand; they show up here as DTensors
    whose GLOBAL shape is the TP-local shape, so they get the same manual TP narrow first.
    Params absent from the checkpoint (``structural.*``) are zero-filled."""
    from omni_reason.weights import safe_open
    from torch.distributed.tensor import DTensor  # noqa: PLC0415
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset  # noqa: PLC0415

    tp_r = tp_mesh.get_local_rank() if tp_mesh is not None else 0
    tp_w = tp_mesh.size() if tp_mesh is not None else 1
    stats = {"shard": 0, "tp_gain_shard": 0, "zero_init": 0, "plain": 0}
    with torch.no_grad(), safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for name, p in model.named_parameters():
            local = p.to_local() if isinstance(p, DTensor) else p
            if name not in keys:
                local.zero_(); stats["zero_init"] += 1
                continue
            full = f.get_tensor(name)                       # one tensor in host RAM
            if tuple(full.shape) != tuple(p.shape):         # hand-narrowed TP gain (TPRMSNorm)
                step = full.shape[0] // tp_w
                full = full.narrow(0, tp_r * step, step)
                stats["tp_gain_shard"] += 1
                assert tuple(full.shape) == tuple(p.shape), (name, full.shape, p.shape)
            if isinstance(p, DTensor):
                lshape, goff = compute_local_shape_and_global_offset(
                    tuple(p.shape), p.device_mesh, p.placements)
                sl = tuple(slice(o, o + n) for o, n in zip(goff, lshape))
                src = full[sl]
                stats["shard"] += 1
            else:
                src = full; stats["plain"] += 1
            assert tuple(src.shape) == tuple(local.shape), (name, src.shape, local.shape)
            local.copy_(src.to(dtype))
            del full
    return stats


def apply_fsdp2(model: torch.nn.Module, dp_mesh, *, blocks_attr: str = "blocks",
                mp_policy: Any | None = None,
                reshard_after_forward: bool | int = True,
                reshard_after_forward_blocks: int | None = None,
                forward_prefetch: int = 0, backward_prefetch: int = 0) -> int:
    """Shard ``model`` for FSDP2 over ``dp_mesh``.

    Wraps each transformer block (``getattr(model, blocks_attr)``) then the whole
    model, so params/grads/AdamW state shard over the dp axis (all_gather fwd /
    reduce_scatter bwd). Returns the number of blocks sharded.

    ``mp_policy`` (an FSDP2 ``MixedPrecisionPolicy``, see ``fsdp2_mp_policy``)
    enables standard mixed precision: the SHARDED params keep their dtype (fp32
    master weights — the model must NOT have been cast to bf16 before this),
    fwd/bwd all-gather bf16 working copies, and the gradient reduce-scatter runs
    in ``reduce_dtype`` (fp32), so the optimizer sees fp32 shards and holds fp32
    Adam moments. ``None`` shards whatever dtype the params already have —
    pure-bf16 master weights and Adam moments when the caller pre-cast to bf16,
    a known cause of training divergence.

    ``reshard_after_forward`` is FSDP2's post-forward policy, forwarded to every
    ``fully_shard`` call. ``True`` (the default) is unchanged behaviour: free each
    unit's all-gathered parameters after forward and RE-GATHER them in backward.
    ``False`` keeps them resident, trading HBM for time — **measured −320.7 ms
    (−15.56%) for +0.809 GB per rank**, with losses **bit-identical at the exact
    IEEE-754 level**, at 8L / tp2 × sp1 × fsdp2 / T=2576. See
    ``configs.ParallelConfig.reshard_after_forward`` for the full trade, the
    dp-independence caveat, and what it competes with.

    ⚠ MEASURED DECOMPOSITION, which is why this is applied to blocks AND root
    uniformly rather than selectively: the win is **98.8% in the BLOCK units**
    (−316.7 ms alone) and **exactly 0.0 in the ROOT unit** (−6.7 ms, inside a
    ~21 ms noise floor, and +0.000 GB). Applying it to the root is therefore
    free in both directions; it is included for uniformity, not for gain.

    Order note: this only shards. The caller then does ``model.to(device)`` and,
    if compiling, per-block ``blk.compile(backend="neuron", dynamic=False)``.
    """
    from torch.distributed.fsdp import fully_shard  # noqa: PLC0415

    kw = {"mp_policy": mp_policy} if mp_policy is not None else {}
    # Only pass the kwarg when it deviates from FSDP2's own default, so the
    # default path stays byte-identical to a call without the kwarg.
    if reshard_after_forward is not True:
        kw["reshard_after_forward"] = reshard_after_forward
    # ``reshard_after_forward_blocks=N`` restricts the non-default policy to the
    # first N blocks; later blocks and the root use FSDP2's default (True).
    kw_default = {k: v for k, v in kw.items() if k != "reshard_after_forward"}
    blocks = getattr(model, blocks_attr)
    n = 0
    for i, blk in enumerate(blocks):
        use = kw if (reshard_after_forward_blocks is None
                     or i < reshard_after_forward_blocks) else kw_default
        fully_shard(blk, mesh=dp_mesh, **use)
        n += 1
    fully_shard(model, mesh=dp_mesh,
                **(kw if reshard_after_forward_blocks is None else kw_default))
    if reshard_after_forward_blocks is not None:
        logger.info("fsdp2 reshard_after_forward=%r on first %d/%d blocks (rest + root default)",
                    reshard_after_forward, min(reshard_after_forward_blocks, n), n)
    if forward_prefetch or backward_prefetch:
        logger.info("fsdp2 prefetch: %s", configure_fsdp_prefetch(
            model, forward_prefetch=forward_prefetch, backward_prefetch=backward_prefetch, blocks_attr=blocks_attr))
    # Tag so training/train.py's `model.to(dtype)` knows to keep its hands off:
    # casting the sharded params to bf16 AFTER wrapping would turn the fp32
    # masters back into pure-bf16 state and silently undo the whole policy.
    model._fsdp_mp_active = mp_policy is not None
    return n


def _patch_dtensor_deepcopy_for_neuron() -> None:
    """Make ``torch.compile`` of DTensor params work on Neuron.

    Dynamo's ``DTENSOR_SPEC_MATCH`` guard does ``deepcopy(dtensor_param)`` to
    snapshot its spec (torch ``_dynamo/guards.py``). The deepcopy recurses into
    the ``DeviceMesh`` -> ``ProcessGroupNeuron`` (a pybind C++ object with no
    ``__deepcopy__``/``__reduce__``) and dies with
    ``TypeError: cannot pickle 'ProcessGroupNeuron'``. A DeviceMesh / ProcessGroup
    is a stable per-rank singleton, so a no-op ``__deepcopy__`` (return ``self``)
    is semantically correct — the guard's ``_check_equals`` only needs to
    reference the same mesh — and lets the guard build. Idempotent.
    """
    from torch.distributed.device_mesh import DeviceMesh  # noqa: PLC0415
    from torch.distributed.distributed_c10d import ProcessGroup  # noqa: PLC0415

    if getattr(DeviceMesh, "_neuron_deepcopy_patched", False):
        return
    DeviceMesh.__deepcopy__ = lambda self, memo=None: self
    ProcessGroup.__deepcopy__ = lambda self, memo=None: self
    DeviceMesh._neuron_deepcopy_patched = True


def compile_blocks(model: torch.nn.Module, *, blocks_attr: str = "blocks") -> int:
    """Per-block ``torch.compile(backend="neuron")`` — call AFTER ``.to(device)``.

    Whole-forward compile graph-breaks AND NaNs under FSDP2 on Neuron; compile
    each fully_shard'd block in place, top-level forward stays eager. Applies the
    DTensor-deepcopy patch so Dynamo's DTENSOR_SPEC_MATCH guard can build on Neuron
    (see ``_patch_dtensor_deepcopy_for_neuron``).
    """
    _patch_dtensor_deepcopy_for_neuron()
    blocks = getattr(model, blocks_attr)
    n = 0
    for blk in blocks:
        blk.compile(backend="neuron", dynamic=False)
        n += 1
    return n


def fsdp2_mp_policy(param_dtype: torch.dtype = torch.bfloat16,
                    reduce_dtype: torch.dtype = torch.float32) -> Any:
    """Standard mixed precision for ``fully_shard``: fp32 sharded master params,
    bf16 all-gathered working copies for fwd/bwd, fp32 gradient reduce-scatter.

    This is the FSDP2 ``MixedPrecisionPolicy`` — NOT FSDP1's ``MixedPrecision``,
    which ``fully_shard`` silently ignores. The optimizer sees the fp32 sharded
    params, so Adam moments are fp32, and gradients are reduced in fp32.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy  # noqa: PLC0415
    # cast_forward_inputs=False: FSDP2's default (True) casts EVERY floating input of a
    # wrapped unit to param_dtype in its pre-forward -- at the ROOT that turned the fp32 RoPE coordinates
    # `positions` (B,3,T,2) into bf16 BEFORE `rope_freqs` (bf16 is integer-exact only to 256; coordinates
    # reach ~2000, i.e. neighbouring positions collapsed onto one angle), silently defeating the explicit
    # fp32-positions contract of training/train.py::_cast_batch_ and diverging from inference, which has no
    # FSDP wrap. The model already casts what must be bf16 (tokens / context via _cast_batch_; the cos/sin
    # tables via rope_freqs(dtype=x.dtype)), so compute stays bf16 and only the coordinates regain fp32.
    return MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype, cast_forward_inputs=False)


__all__ = ["apply_fsdp2", "compile_blocks", "fsdp2_mp_policy"]
