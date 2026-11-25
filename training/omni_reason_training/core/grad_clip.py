"""Gradient-norm clipping that is correct under TP × SP × FSDP2.

``fit`` (``training.train``) calls ``tp_shard_state`` once at start-up and
``clip_grad_norm`` every optimizer step.

Two facts drive the design (details in ``clip_grad_norm``):

* under TP only the sharded block linears' grads are DTensors, so torch's
  foreach ``clip_grad_norm_`` rejects the plain/DTensor mix;
* ``TPRMSNorm`` q/k-norm gains are MANUALLY TP-sharded plain params that
  ``full_tensor()`` never gathers, so their sum of squares must be reduced over
  the tp group explicitly — or every tp rank clips with a different ``coef`` and
  the replicated params drift apart (a divergence that compounds every step).
"""

from __future__ import annotations

import torch
import torch.distributed as dist

try:
    from torch.distributed.tensor import DTensor
except Exception:  # pragma: no cover - torch without DTensor
    DTensor = ()  # type: ignore[assignment,misc]

__all__ = ["clip_grad_norm", "tp_shard_state"]


def tp_shard_state(model):
    """(tp_group, {id(param)}) for the MANUALLY TP-sharded plain params.

    ``TPRMSNorm`` q/k-norm gains are plain ``nn.Parameter``s holding a disjoint
    ``full_dim // tp`` slice per rank (``parallel/tp.py``), NOT DTensors on the tp
    mesh. Returns ``(None, frozenset())`` when TP is not in use."""
    try:
        from omni_reason.parallel.tp import TPRMSNorm  # noqa: PLC0415
    except Exception:
        return None, frozenset()
    mods = [m for m in getattr(model, "_orig_mod", model).modules()
            if isinstance(m, TPRMSNorm)]
    if not mods or mods[0].mesh.size() <= 1:
        return None, frozenset()
    return mods[0].mesh.get_group(), frozenset(id(m.weight) for m in mods)


def clip_grad_norm(parameters, max_norm: float, tp_group=None,
                   tp_shard_ids=frozenset()) -> float:
    """Grad-norm clip tolerant of a mix of plain tensors and DTensors. Returns
    the PRE-clip global norm (``0.0`` when no parameter has a gradient).

    Under tensor parallelism only the sharded block linears' grads are DTensors;
    embeddings / norms / head grads stay plain — and torch's foreach
    `clip_grad_norm_` rejects the mix (`_foreach_norm: mixed Tensor and DTensor`).
    When no DTensor is present this defers to the stock clip, so the
    non-parallel path is byte-for-byte unchanged. Otherwise it computes the
    global norm from the LOCAL shards — grouping DTensor grads by
    ``(mesh, placements)`` and doing one ``all_reduce`` per distinct signature
    (3-4 total) instead of a ``full_tensor()`` all-gather per parameter (~1440
    at 48L) — then rescales in place with a plain-scalar `mul_`, which DTensors
    accept. Measured 2,467 -> 2,052 ms/step (-16.8%) at 8L / tp2 x sp1 x
    fsdp2 / T=2576 on trn2.3xlarge; also 371 -> 323 NEFFs.

    ``tp_group`` / ``tp_shard_ids`` fix a confirmed divergence bug:
    ``full_tensor()`` gathers only the **FSDP (dp)** mesh, NOT the manual TP shard
    of the ``TPRMSNorm`` gains — the same trap ``_save_consolidated`` documents and
    corrects. Without this, each tp rank sums a different slice of those gains into
    ``total_norm``, so the ranks compute different ``coef`` and rescale gradients
    differently. The TP-**replicated** params (``patchify_proj``, ``proj_out``,
    ``structural.*``, adaln, ``scale_shift_table``) stay coherent only while every
    tp rank applies an identical update, so that drift compounds every step until
    the tp group's forward is internally inconsistent — loss collapses and never
    recovers. It is dormant while ``total_norm <= max_norm`` (``coef`` clamps to
    1.0 and nothing is rescaled), which is why it only bites once the LR reaches
    peak and clipping starts engaging.

    Only the manual-shard terms are summed over the tp group. Everything else is
    (nearly) identical on every tp rank, so summing it too would over-count by a
    factor of tp -- "nearly": the TP-replicated grads differ by bf16 collective
    noise (<2.5%), so the assembled scalar is finally MAX-reduced over WORLD
    and every rank uses the same total_norm / coef / skip
    decision. ``clip_grad_norm.last_spread`` holds max-min of the per-rank norm.

    ⚠ The manual-shard test is deliberately the FIRST branch of the dispatch
    below and is NOT an ``elif`` on ``isinstance(g, DTensor)``. Under
    ``tp>1 AND dp>1`` FSDP2 re-wraps the ``TPRMSNorm`` gain as a dp-mesh DTensor,
    so a DTensor-first dispatch skips the tp reduce entirely and reintroduces
    that divergence. See the long comment at the dispatch."""
    parameters = [p for p in parameters if p.grad is not None]
    if not parameters:
        return 0.0
    grads = [p.grad for p in parameters]
    if not any(isinstance(g, DTensor) for g in grads):
        return float(torch.nn.utils.clip_grad_norm_(parameters, max_norm))

    # --- sum of squares, WITHOUT gathering any gradient -----------------------
    # A DTensor's local shard is disjoint from its peers' along every Shard()
    # dim and identical along every Replicate() dim, so the global sum of
    # squares is obtained by summing local shards and reducing ONCE per
    # distinct (mesh, placements) signature, dividing out the replica count.
    # Grouping by signature keeps this exact for every placement, including the
    # ``_StridedShard`` that FSDP2 produces when it reshards a TP-sharded
    # tensor.
    dt_groups: dict = {}
    plain_rep, tp_shard_grads = [], []
    for p, g in zip(parameters, grads):
        # ORDER IS LOAD-BEARING: the manual-TP-shard test MUST come before the
        # DTensor test, and must NOT be an ``elif`` on it.
        #
        # ``apply_parallel`` runs FSDP2 AFTER TP, and ``fully_shard`` converts
        # every param it wraps -- including the plain ``TPRMSNorm`` gain -- into
        # a DTensor on the **dp** mesh. So under ``tp>1 AND dp>1`` (which is
        # the production layout, e.g. tp4 x sp1 x fsdp16) the gain's grad IS a DTensor,
        # a ``isinstance(g, DTensor)``-first dispatch wins, and the
        # ``tp_shard_ids`` branch is never reached. Its ssq is then reduced over
        # the dp mesh only and the OTHER tp positions' disjoint halves of the
        # same logical gain are silently dropped -- so each tp position computes
        # a DIFFERENT total_norm, a different ``coef``, and rescales the
        # TP-replicated params differently. That is precisely the
        # divergence bug this argument pair exists to fix.
        #
        # These two facts are independent and both must be handled: FSDP shards
        # the gain over dp (needs the dp reduce) AND TP shards it over tp (needs
        # the tp reduce). The pre-refactor code got this right by doing
        # ``full_tensor()`` (the dp gather) and THEN an unconditional
        # ``id(p) in tp_shard_ids`` test; the local-shard rewrite turned that
        # two-step into an either/or.
        if id(p) in tp_shard_ids:
            tp_shard_grads.append(g)    # manual TP shard (TPRMSNorm gains)
        elif isinstance(g, DTensor):
            dt_groups.setdefault((g.device_mesh, tuple(g.placements)), []).append(
                g.to_local())
        else:
            plain_rep.append(g)         # identical on every rank

    def _ssq(ts):
        # ONE multi-tensor norm kernel per list instead
        # of pow/sum per tensor (~1,400 launches per step on Neuron; the clip
        # phase measured 0.66 s = 12% of the exp035 step). Same math: sum of
        # squared L2 norms == sum of squares. fp32 accumulation via .float().
        ts = [t.detach() for t in ts]
        if not ts:
            return torch.zeros((), dtype=torch.float32)
        norms = torch._foreach_norm(ts)
        return torch.stack([n.float() for n in norms]).pow(2).sum()

    dev = (grads[0].to_local() if isinstance(grads[0], DTensor) else grads[0]).device
    ssq = torch.zeros((), device=dev, dtype=torch.float32)

    for (mesh, placements), locals_ in dt_groups.items():
        part = _ssq(locals_)
        if dist.is_initialized():
            # Reduce over exactly this mesh's ranks. A flattened process group
            # spanning the whole mesh is what ``full_tensor()`` would have used.
            if mesh.ndim == 1:
                grp = mesh.get_group()
            else:
                # A group spanning every rank of this mesh -- what
                # ``full_tensor()`` would have gathered over. ``_flatten()`` is
                # the only API that exposes it; fall back to WORLD when the
                # mesh already spans it (the common case).
                try:
                    grp = mesh._flatten().get_group()
                except (AttributeError, RuntimeError):
                    if mesh.size() != dist.get_world_size():
                        raise
                    grp = None          # None == WORLD
            dist.all_reduce(part, op=dist.ReduceOp.SUM, group=grp)
        replicas = 1
        for dim, pl in enumerate(placements):
            if pl.is_replicate():
                replicas *= mesh.size(dim)
        if replicas > 1:
            part = part / replicas
        ssq = ssq + part

    if plain_rep:
        ssq = ssq + _ssq(plain_rep)

    # ``full_tensor()`` gathers only the FSDP (dp) mesh, never the manual TP
    # shard of the ``TPRMSNorm`` gains, so those must be summed over the tp
    # group explicitly -- see the divergence bug described above. Everything
    # else is already identical on every tp rank; summing it too would
    # over-count by a factor of tp.
    #
    # TWO reductions are needed here, not one, and which apply depends on the
    # layout (see the ORDER IS LOAD-BEARING note above):
    #   * dp: when FSDP2 has wrapped the gain it is a DTensor whose local shard
    #     is only ``1/dp`` of THIS tp position's slice -> reduce over its own
    #     mesh to recover the tp position's full slice;
    #   * tp: each tp position holds a DISJOINT slice of the logical gain ->
    #     reduce over the tp group to recover the whole parameter.
    if tp_shard_grads:
        locals_ = [(g.to_local() if isinstance(g, DTensor) else g)
                   for g in tp_shard_grads]
        tp_ssq = _ssq(locals_)
        if dist.is_initialized():
            # (a) FSDP (dp) axis, only if these grads are actually dp-sharded.
            dt = next((g for g in tp_shard_grads if isinstance(g, DTensor)), None)
            if dt is not None:
                mesh = dt.device_mesh
                if mesh.ndim == 1:
                    grp = mesh.get_group()
                else:
                    try:
                        grp = mesh._flatten().get_group()
                    except (AttributeError, RuntimeError):
                        if mesh.size() != dist.get_world_size():
                            raise
                        grp = None
                dist.all_reduce(tp_ssq, op=dist.ReduceOp.SUM, group=grp)
            # (b) the manual TP axis -- disjoint slices, always summed.
            if tp_group is not None:
                dist.all_reduce(tp_ssq, op=dist.ReduceOp.SUM, group=tp_group)
        ssq = ssq + tp_ssq

    # make the SCALAR identical on every rank. Under tp>1 x dp>1 the TP-REPLICATED
    # params (patchify_proj, proj_out, adaln, structural.*, scale_shift_table, norm_out ...) are 1-D
    # dp-mesh DTensors after FSDP2, so their sum of squares above was reduced over THIS tp position's
    # dp group only -- and the four tp positions hold slightly different replicated grads (bf16
    # collective order; the <2.5% residual train.py documents). Without agreement here, coef and the
    # skip-step decision are per-tp-position: a spike whose norm lands inside that spread around
    # skip_step_grad_norm makes some tp ranks step and others skip (CPU repro: 4.9505 vs 5.0495 at a
    # 5.0 threshold), leaving replicated params and Adam moments one step apart for the rest of the run.
    # One 4-byte MAX all-reduce over WORLD closes it; a MIN alongside exposes the spread as a tripwire.
    if dist.is_initialized() and dist.get_world_size() > 1:
        mn = ssq.clone()
        dist.all_reduce(ssq, op=dist.ReduceOp.MAX)
        dist.all_reduce(mn, op=dist.ReduceOp.MIN)
        clip_grad_norm.last_spread = float(ssq.sqrt() - mn.sqrt())   # max-min of the per-rank norm
    else:
        clip_grad_norm.last_spread = 0.0
    total_norm = ssq.sqrt()
    coef = float((max_norm / (total_norm + 1e-6)).clamp(max=1.0))
    if coef < 1.0:
        # multi-tensor scale (one kernel per device/dtype group) on the LOCAL
        # tensors: a DTensor's to_local() shares storage, so in-place scaling of
        # the locals scales the DTensor grads.
        locals_ = [(g.to_local() if isinstance(g, DTensor) else g).detach() for g in grads]
        torch._foreach_mul_(locals_, coef)
    return float(total_norm)


clip_grad_norm.last_spread = 0.0   # max-min of the per-rank pre-clip norm at the last call (set under dist)
