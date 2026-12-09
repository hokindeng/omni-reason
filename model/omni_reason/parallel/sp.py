"""Sequence parallel for `VideoDiT` — shard activations over the token dim.

Each ``sp`` rank holds ``T // sp`` tokens; self-attention all-gathers K/V so every
rank's local queries attend the full sequence (backward reduce-scatters dK/dV
automatically). Composes with TP on the ``("sp","tp")`` sub-mesh: TP shards heads
(``H // tp``), SP shards tokens (``T // sp``). Closes activation memory that FSDP
(params/grads/optimizer) does not.

The collectives + shard/gather helpers below are model-agnostic and correct.

SP=2 reproduces the non-parallel forward bit-exactly and degree-1 reduces
bit-exactly. The hooks are live in
`VideoDiT.forward`: the token dim of `x`/`ada`/`pe`/`mask`/`bounds` is sharded to
`T//sp` before the block loop (`shard_sequence`) and the output `gather_sequence`d
back. RoPE is applied per rank with the LOCAL `pe` to both Q and K *before* the
K/V all-gather, so each gathered key carries its own position's rotation; local Q
then attends the full K/V via `attn.attend`. Not yet validated on device for very
long sequences: broadcast-`mask` sharding and `bounds` slicing.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

logger = logging.getLogger("omni_reason.parallel.sp")

# Escape hatch for the SP gradient mean-reduce (see ``reduce_sp_grads``). Set
# OMNI_REASON_SP_GRAD_REDUCE=0 to skip the reduction, which inflates the gradients
# of every parameter by a factor that depends on ``sp`` — for debugging/bisection
# ONLY; training with it disabled is incorrect.
_SP_GRAD_REDUCE = os.environ.get("OMNI_REASON_SP_GRAD_REDUCE", "1") != "0"


# ---------------------------------------------------------- mesh sp accessors
# Degrade gracefully when the mesh has no "sp" axis (sp==1): world 1 / rank 0 /
# no group, so shard_sequence/gather_sequence become no-ops.
def _has_sp(mesh) -> bool:
    return "sp" in (mesh.mesh_dim_names or ())


def sp_group(mesh):
    g = getattr(mesh, "_sp_group", None)
    if g is not None:
        return g
    return mesh["sp"].get_group() if _has_sp(mesh) else None


def sp_world_size(mesh) -> int:
    n = getattr(mesh, "_sp_size", None)
    if n is not None:
        return n
    return mesh["sp"].size() if _has_sp(mesh) else 1


def sp_local_rank(mesh) -> int:
    r = getattr(mesh, "_sp_local_rank", None)
    if r is not None:
        return r
    return mesh["sp"].get_local_rank() if _has_sp(mesh) else 0


# --------------------------------------------------------------- collectives
class _AllGatherSeq(torch.autograd.Function):
    """All-gather along ``seq_dim`` across ``group``; backward reduce-scatters
    (returns this rank's slice of the summed gradient)."""

    @staticmethod
    def forward(ctx, x, group, world, seq_dim):
        ctx.group, ctx.world, ctx.seq_dim = group, world, seq_dim
        ctx.local = x.shape[seq_dim]
        parts = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(parts, x.contiguous(), group=group)
        return torch.cat(parts, dim=seq_dim)

    @staticmethod
    def backward(ctx, grad):
        grads = list(grad.chunk(ctx.world, dim=ctx.seq_dim))
        out = torch.empty_like(grads[0])
        dist.reduce_scatter(out, [g.contiguous() for g in grads], group=ctx.group)
        return out, None, None, None


@torch.compiler.disable(recursive=True)
def all_gather_seq(x, group, world, seq_dim=1):
    # compiler.disable: a raw c10d collective inside a torch.compile(backend=
    # "neuron") region SIGSEGVs; this forces a clean graph-break so the
    # collective runs eager while surrounding block compute still compiles
    # (validated on a trn2 DP2xSP2 per-block probe).
    return _AllGatherSeq.apply(x, group, world, seq_dim)


def shard_sequence(x: torch.Tensor, mesh, seq_dim: int = 1) -> torch.Tensor:
    """Take this SP rank's ``T // sp`` slice along ``seq_dim`` (no communication).
    No-op when sp==1."""
    world, r = sp_world_size(mesh), sp_local_rank(mesh)
    if world == 1:
        return x
    t = x.shape[seq_dim]
    if t % world != 0:
        raise ValueError(f"seq len {t} not divisible by sp world {world}")
    step = t // world
    return x.narrow(seq_dim, r * step, step).contiguous()


def gather_sequence(x: torch.Tensor, mesh, seq_dim: int = 1) -> torch.Tensor:
    """All-gather the full sequence back along ``seq_dim`` (autograd-aware).
    No-op when sp==1."""
    if sp_world_size(mesh) == 1:
        return x
    return all_gather_seq(x, sp_group(mesh), sp_world_size(mesh), seq_dim)


# ------------------------------------------------- SP gradient reduction (fix)
def reduce_sp_grads(model, mesh) -> int:
    """MEAN-reduce every parameter gradient over the SP group. Call ONCE after
    ``backward()`` and BEFORE the grad-norm clip / optimizer step. No-op at
    ``sp == 1``. Returns the number of gradients reduced.

    WHY THIS IS REQUIRED, and why a mean (not a sum, and not a scale on the
    sharded path). Without it, ``sp=2`` inflates the global grad norm by 5.6% at
    the test geometry and ``patchify_proj.weight``'s gradient by exactly 2.0x.

    ``VideoDiT.forward`` shards the token dim for the block stack and gathers it
    back for the output head, but the LOSS is computed by every rank from the
    GATHERED full-length output (``training.train.training_step`` returns a masked
    mean over all T). So each SP rank's autograd graph realises the **entire**
    objective ``L``, not a ``1/sp`` share of it — every rank's loss is the same
    number (verified: 53.799366 on both ranks at sp=2).

    ``_AllGatherSeq.backward`` reduce-scatters, i.e. SUMS the incoming cotangent
    across the SP group before taking this rank's slice. That is the correct
    adjoint of an all-gather **when the downstream objective is partitioned**
    (``L = sum_r L_r``, so each rank contributes a distinct term). Here it is
    replicated instead, so the sum adds ``sp`` identical copies and injects a
    factor ``sp`` at the shard boundary. That factor then propagates backwards
    through the whole block stack and through ``shard_sequence``'s ``narrow``
    into the pre-shard parameters.

    Note where the defect is NOT: ``shard_sequence``'s ``narrow`` has a perfectly
    correct autograd rule (the adjoint is a zero-pad, verified in isolation).
    Nothing is "missing" there. The factor is injected by the GATHER's backward.

    That distinction determines the fix. After backward, for every parameter:

        post-gather params (``proj_out``, ``norm_out``, ``scale_shift_table``)
            g_r = g*        -- identical on every rank; they see full-length x
        block + pre-shard params (``patchify_proj``, ``adaln``, all ``blocks.*``)
            g_r = sp * c_r  -- where c_r is this rank's true contribution and
                               sum_r c_r = g*

    A MEAN over the SP group is exactly right for BOTH classes simultaneously:
    ``(1/sp) sum_r g_r`` gives ``g*`` in the first case (mean of identical
    values) and ``(1/sp) sum_r sp*c_r = sum_r c_r = g*`` in the second. Measured
    worst-case relative error over 73 live parameters: 1.7e-06 at sp=2 (fp32
    forward, fp64 accumulation) — the reduction is exact to fp32 rounding.

    Why NOT the alternatives:

    * **A ``1/sp`` gradient scale on the sharded path** (e.g. a ``* (1/sp)``
      autograd hook inside ``shard_sequence``) is wrong because it treats only
      the pre-shard parameters. It cannot fix the block parameters, whose slices
      ``c_r`` genuinely DIFFER per rank and must be summed, not merely rescaled.
      Scaling ``g_r`` by ``1/sp`` leaves ``c_r``, not ``sum_r c_r``. It would also
      double-correct the post-gather params, which are already right.
    * **A SUM all-reduce** is wrong for the same reason from the other side: it is
      correct for the block params (up to the ``sp`` factor) but multiplies the
      already-correct post-gather params by ``sp``.
    * **An autograd-aware shard primitive whose backward all-gathers** does not
      help either. ``narrow``'s adjoint is already exact; replacing it with an
      all-gather would be a different (wrong) function. The asymmetry to fix lives
      in the objective's replication, not in the shard.
    * A **partitioned loss** (each rank computing the loss on its own token slice
      only) would make ``_AllGatherSeq.backward``'s reduce_scatter correct as
      written and need no reduction here at all — verified: SUM then reproduces
      the non-parallel gradient to 1.7e-06. That is the cleaner design, but it
      changes the loss computation in ``training_step`` and interacts with the
      masked-mean denominator, so it is deliberately NOT done here. This function
      is the minimal, local correction.

    Composition with the other axes is safe: the reduction is over the SP group
    ONLY. FSDP2 (dp) already reduce-scatters gradients on its own axis, and the
    TP axis holds either DTensors (whose placements carry their own semantics) or
    disjoint manual shards; neither is touched by an SP-group mean. DTensor grads
    are reduced through ``.to_local()``, which is the correct per-rank view — the
    SP factor is a scalar on the whole tensor, so it commutes with any placement.
    """
    world = sp_world_size(mesh)
    if world == 1:
        return 0
    if not _SP_GRAD_REDUCE:
        logger.warning("reduce_sp_grads: DISABLED by "
                       "OMNI_REASON_SP_GRAD_REDUCE=0 — gradients will be "
                       "inflated by ~sp. Debugging only.")
        return 0
    grp = sp_group(mesh)
    n = 0
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad
        local = g.to_local() if hasattr(g, "to_local") else g
        dist.all_reduce(local, op=dist.ReduceOp.SUM, group=grp)
        local.div_(world)
        n += 1
    return n


# --------------------------------------------------- SP self-attention install
def _make_sp_attn_forward(attn, sp_grp, sp_sz: int):
    """Replacement self-``Attention.forward`` for sequence parallelism.

    Inputs are token-sharded (``T_local`` per rank, done in ``VideoDiT.forward``).
    RoPE is applied to Q **and** K with the LOCAL ``pe`` first — so after the K/V
    all-gather every key already carries its own position's rotation — then Q
    (local) attends the gathered full K/V via the ``attn.attend`` backend
    (same sdpa/nki path + mask/bounds as non-SP). At ``sp==1`` the gathers are
    no-ops and this equals the stock ``Attention.forward`` exactly.

    Must mirror ``Attention.forward`` term for term. In particular the per-head
    gate (``_apply_head_gate``, ``2*sigmoid(to_gate_logits(x))``) is applied
    here for the same reason it is applied there: omitting it both changes the
    function AND leaves ``to_gate_logits`` with **no gradient at all**. The
    omission is invisible at fresh init because ``to_gate_logits`` is zero-init
    and ``2*sigmoid(0) == 1`` exactly — a warm
    start or a single optimizer step makes it live. The gate is computed from the
    LOCAL ``x`` and applied to the LOCAL query rows, so it needs no collective:
    it is a per-token elementwise scale, and this rank owns exactly its own
    tokens.
    """
    from omni_reason._vendor.reason.model.transformer.rope import apply_rope  # noqa: PLC0415
    from omni_reason._vendor.reason.model.transformer.transformer import _apply_head_gate  # noqa: PLC0415

    def sp_forward(x, pe=None, mask=None, bounds=None):
        q = attn.q_norm(attn.to_q(x))
        k = attn.k_norm(attn.to_k(x))
        v = attn.to_v(x)
        if pe is not None:                       # local pe: rotate BEFORE gather
            q = apply_rope(q, *pe, attn.heads)
            k = apply_rope(k, *pe, attn.heads)
        k = all_gather_seq(k, sp_grp, sp_sz, 1)  # (B, T_full, inner)
        v = all_gather_seq(v, sp_grp, sp_sz, 1)
        b, tq, _ = q.shape
        tk = k.shape[1]
        q = q.view(b, tq, attn.heads, -1).transpose(1, 2)
        k = k.view(b, tk, attn.heads, -1).transpose(1, 2)
        v = v.view(b, tk, attn.heads, -1).transpose(1, 2)
        o = attn.attend(q, k, v, mask=mask, bounds=bounds)   # attention backend
        o = o.transpose(1, 2).reshape(b, tq, -1)             # (B, T_local, H*D)
        o = _apply_head_gate(o, x, attn.to_gate_logits, attn.heads)
        return attn.to_out(o)

    return sp_forward


def install_sp_self_attention(model, mesh) -> int:
    """Patch every ``blocks.{i}.attn.forward`` for sequence-parallel attention and
    record ``model._sp_mesh = mesh`` (read by ``VideoDiT.forward`` to shard the
    token dim). Cross-attention (``attn2``) stays full (text context is small).
    Returns the number of blocks patched.

    Refuses the ``nki_flash`` backend when ``sp > 1``: both nki paths in
    ``model/transformer/attention.py`` reshape K/V with the LOCAL Q length
    (``k.reshape(b*h, t_q, dh)``), but after the all-gather K/V carry
    ``sp * T_local`` rows — a guaranteed reshape crash (and, even if reshaped,
    the fabricated ``[0, T_local)`` bounds would hide the gathered keys). This
    is the one place the SP mesh and the attention backend meet, so the check
    lives here rather than in a config validator that can be bypassed. The
    check applies only when the attention module still defines that backend."""
    import types  # noqa: PLC0415

    from omni_reason._vendor.reason.model.transformer import attention as _attention  # noqa: PLC0415
    nki_flash_attention = getattr(_attention, "nki_flash_attention", None)
    grp, sz = sp_group(mesh), sp_world_size(mesh)
    n = 0
    for name, block in model.named_modules():
        if name.startswith("blocks.") and name.count(".") == 1:
            attn = getattr(block, "attn", None)
            if attn is None:
                continue
            if sz > 1 and nki_flash_attention is not None and getattr(attn, "attend", None) is nki_flash_attention:
                raise ValueError(
                    f"{name}.attn uses attention_backend='nki_flash', which is not "
                    f"supported with sequence parallel sp={sz}: K/V are gathered to "
                    f"sp*T_local rows but the nki paths reshape them with the local "
                    "Q length. Use model.attention_backend: sdpa with sp > 1.")
            attn.forward = types.MethodType(
                lambda self, *a, _f=_make_sp_attn_forward(attn, grp, sz), **k: _f(*a, **k),
                attn,
            )
            n += 1
    model._sp_mesh = mesh
    return n


__all__ = [
    "sp_group", "sp_world_size", "sp_local_rank",
    "all_gather_seq", "shard_sequence", "gather_sequence", "reduce_sp_grads",
    "install_sp_self_attention",
]
