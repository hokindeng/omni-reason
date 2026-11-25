"""The original flow-matching training loop, with complete-state lifecycle hooks."""

from __future__ import annotations

import base64
import dataclasses
import json
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from omni_reason_training.settings import TrainingConfig
from omni_reason._vendor.reason.model.diffusion import GaussianNoiser
from omni_reason_training.core.checkpoint import (
    _save_ckpt,
    _save_consolidated,
    link_or_copy,
    relift_local_shards,
)
from omni_reason_training.core.grad_clip import clip_grad_norm, tp_shard_state
from omni_reason_training.core.sigma_samplers import sample_sigma

try:
    from torch.distributed.tensor import DTensor
except Exception:  # pragma: no cover - torch without DTensor
    DTensor = ()  # type: ignore[assignment,misc]

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}  # TrainingConfig.dtype -> torch
_NAN_SKIP_LIMIT = 10   # consecutive non-finite micro-losses before aborting

if TYPE_CHECKING:
    from omni_reason_training.engine.runtime import Runtime

# The cold entry binds one lifecycle controller before calling this module.
_base: Runtime | None = None


# ------------------------------------------------------------ training step
def training_step(
    model, x0, positions, denoise_mask, *,
    noiser: GaussianNoiser, sigma_kind: str = "uniform",
    sigma_alpha_low: float = 0.15,
    mask: torch.Tensor | None = None,
    context: torch.Tensor | None = None,
    context_mask: torch.Tensor | None = None,
    roles: torch.Tensor | None = None,
    role_position_ids: torch.Tensor | None = None,
    alignments: torch.Tensor | None = None,
    modality_ids: torch.Tensor | None = None,
    bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
    text_dropout_p: float = 0.0,
    generator: torch.Generator | None = None,
    task_loss=None, aux_kinds=None, aux_mask=None, target_shapes=None, metrics: dict | None = None,
) -> torch.Tensor:
    """x0 (B,T,C) clean latent tokens; positions (B,3,T,2); denoise_mask (B,T)
    with 1 = generate / 0 = clean condition; mask (B,1,T,T) the packed-sequence
    self-attention mask (condition/target policy, None = full); context (B,L,Dctx)
    Gemma text embeddings and context_mask (B,L) its padding mask (None =
    unconditioned); roles/role_position_ids/alignments/modality_ids (B,T) the
    structural id axes. ``text_dropout_p`` drops the whole text context for the
    step (classifier-free guidance training) with that probability. Returns a
    scalar fp32 loss (masked mean, reduced in fp32 regardless of model dtype)."""
    b = x0.shape[0]
    # The token-count shift is a function of the number of tokens being
    # DENOISED, not the packed length — in a packed sequence the conditions are
    # clean. The intended high peak (sigma ~0.74) only reproduces with the
    # target count; using the packed length instead put the high peak at 0.818.
    # `.item()` here is outside the compiled region
    # (only `model` is compiled), so it costs no graph break.
    target_len = _base.target_lengths(denoise_mask)
    sigma = sample_sigma(sigma_kind, b, x0.device, generator,
                         alpha_low=sigma_alpha_low,
                         seq_length=target_len).to(x0.dtype)       # (B,)
    x_sigma, noise = noiser(x0, sigma, denoise_mask)
    timesteps = sigma[:, None] * denoise_mask                       # (B,T)

    # CFG training: drop the text context for a fraction of steps so the model
    # also learns the unconditioned score. Batch-level drop keeps the collate
    # all-or-nothing contract (no fully-masked cross-attention rows).
    _base_dropped = False
    if context is not None and text_dropout_p > 0.0:
        _base_dropped = bool(torch.rand((), generator=generator, device=x0.device) < text_dropout_p)
        if _base_dropped:
            context, context_mask = _base.dropped_context(context)
    _base.observe_context(_base_dropped, context is not None)

    v_pred = model(x_sigma, timesteps, positions, mask=mask,
                   context=context, context_mask=context_mask,
                   roles=roles, role_position_ids=role_position_ids,
                   alignments=alignments, modality_ids=modality_ids,
                   bounds=bounds)
    # VELOCITY-parameterised (matches the warm-start weights + the sampler): the model
    # predicts the flow velocity v = noise - x0 = (x_sigma - x0)/sigma; masked MSE
    # on the generated tokens only. Training an x0 target here would fight the
    # velocity-parameterized warm-start weights.
    v_target = noise - x0
    m = denoise_mask.unsqueeze(-1).float()                          # (B,T,1)
    sq_err = (v_pred.float() - v_target.float()).pow(2) * m
    base = sq_err.sum() / m.sum().clamp_min(1) / x0.shape[-1]       # masked mean
    # Task-dispatched auxiliary loss (training/task_losses.py), A/B toggle `training.task_loss`. OFF -> `task_loss` is
    # None and this function returns `base` exactly as before. ON -> total = base + batch-mean(lambda * extras); `metrics`
    # (when given) receives the two detached parts, so the log can keep reporting the BASE loss — the quantity both arms
    # of an A/B share — next to the auxiliary term.
    if task_loss is None or not aux_kinds:
        return base
    aux = task_loss.extras(v_pred, v_target, x0, sigma, denoise_mask, aux_kinds, aux_mask, target_shapes)
    if metrics is not None:
        metrics["base"], metrics["aux"] = base.detach(), aux.detach()
    return base + aux


# ------------------------------------------------------------- LR schedule
def _warmup_cosine(step: int, warmup: int, total: int) -> float:
    """LR multiplier: linear 0 -> 1 over `warmup`, then cosine 1 -> 0."""
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))


def _struct_decay(step: int, start: int, end: int, mult: float) -> float:
    """Fade the structural LR boost from `mult`x back to 1x over [start, end).

    The boost exists only to lift zero-init tables to a useful magnitude fast; a
    uniform LR needs ~1500 steps to get there. Once they have arrived it is pure
    downside, because this group cannot be reined in: AdamW's step is ~lr no
    matter the gradient, `max_grad_norm` clips over ALL parameters jointly, and
    these four tables are 0.05M of a 13B model — their gradient is invisible in
    the global norm, so the clip never touches them.

    A long run bore this out. At step 6500 the structural tables had std 0.0228
    against the body's 0.0178 (1.28x): long since grown, still being pushed at
    10x. Gradients were flat to step 5000 (gnorm median 0.28, zero spikes) and
    then broke — 74% of steps above 5 by 6500, peak 1194 — while the LR was
    DECAYING, which rules out the usual warmup-end explanation. Replaying the
    seeded sampler over the exploding window showed the same family mix as the
    calm window and no outlier latents (max |latent| 13.9 vs 14.4 calm, zero
    NaN), so the data is not the cause.

    Returns the factor to apply ON TOP of the group's base lr, which already
    carries `mult`. Cosine rather than a step change so Adam's moments are not
    invalidated at a single boundary.
    """
    if mult <= 1.0 or step < start:
        return 1.0
    if step >= end:
        return 1.0 / mult
    p = (step - start) / max(end - start, 1)
    cos = 0.5 * (1.0 + math.cos(math.pi * p))       # 1 -> 0
    return (1.0 / mult) + (1.0 - 1.0 / mult) * cos  # 1 -> 1/mult


# ------------------------------------------------------------ data helpers
def _stream(batches):
    """One-shot iterators (incl. infinite generators) are consumed as-is; a
    re-iterable (e.g. DataLoader) is looped over epochs forever.

    EPOCH ADVANCE. Samplers that key their permutation on an
    epoch counter — `WeightedResumableSampler` (`data/even_sampling.py`, seeded
    on `seed + epoch`) and torch's `DistributedSampler` — must be told when an
    epoch ends, or every pass replays the identical index sequence. Without this
    the weighted sampler draws `num_samples` indices WITH REPLACEMENT once and
    repeats that draw forever: measured on a 38,445-row corpus, a single draw
    covered **17,652 unique rows = 45.9%**, so 54% of the corpus was never
    seen. `set_epoch` also resets the
    sampler cursor, which is what makes `state_dict()` resume meaningful.

    The epoch counter continues from the sampler's own `epoch` (restored by
    `fit` on resume), so a resumed run does not fall back to epoch 1 after the
    first pass.
    """
    if iter(batches) is batches:
        yield from batches
    else:
        sampler = getattr(batches, "sampler", None)
        epoch = int(getattr(sampler, "epoch", 0) or 0)
        while True:
            yield from batches
            epoch += 1
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)


def _cast_batch_(batch, dtype: torch.dtype, device=None):
    """Move every batch tensor to `device` and cast the floating CONTENT tensors
    to `dtype` in place — EXCEPT `positions`, which stays fp32 (RoPE coordinate
    precision) though it is still moved to `device`. `device=None` -> move is a
    no-op (CPU smoke tests)."""
    float_cast = {"tokens", "denoise_mask", "attention_mask", "context"}
    for name in ("tokens", "positions", "denoise_mask", "attention_mask",
                 "context", "context_mask", "roles", "role_position_ids",
                 "alignments", "modality_ids", "bound_min", "bound_max", "aux_mask"):
        t = getattr(batch, name, None)
        if t is None or not hasattr(t, "to"):
            continue
        if name in float_cast and t.is_floating_point():
            t = t.to(dtype)
        if device is not None:
            t = t.to(device)
        setattr(batch, name, t)
    return batch


# ------------------------------------------------- collectives + diagnostics
def _multi_rank() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _this_rank() -> int:
    return dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0


def _all_ranks_finite(loss: torch.Tensor) -> bool:
    """COLLECTIVE non-finite-loss guard (prevents multi-rank hang). A per-rank
    skip desyncs FSDP/TP collectives: one rank would skip backward() while peers
    call it -> reduce_scatter/all_gather mismatch. All-reduce MIN of a finiteness
    flag => 0 if ANY rank is non-finite, so every rank takes the same branch
    (skip or proceed) in lockstep."""
    fin = loss.isfinite().detach().to(torch.float32).reshape(1)
    if _multi_rank():
        dist.all_reduce(fin, op=dist.ReduceOp.MIN)
    return fin.item() > 0.0


def _global_mean(x: torch.Tensor) -> float:
    """Mean of a scalar over all ranks (SUM all-reduce / world) — ONE host sync.
    Under SP every rank already holds the same loss (computed on the gathered
    full output, `parallel/sp.py`); under dp>1 each rank sees different data,
    so the mean is the true training loss to watch. `fit` calls this once per
    `log_every` window, not per step."""
    if _multi_rank():
        r = x.detach().clone()
        dist.all_reduce(r, op=dist.ReduceOp.SUM)
        return float(r) / dist.get_world_size()
    return float(x)


def _perrank_gnorm_diag(step: int, grad_norm: float | None) -> None:
    """PER-RANK grad-norm diagnostic (env SOM_PERRANK_GNORM=1). The world MAX-reduce in `clip_grad_norm`, `total_norm` is IDENTICAL on every rank
    (before it, tp positions disagreed by the replicated-grad residual).
    Emit each rank's pre-clip norm so a post-hoc `grep PERRANK | awk` can confirm
    all ranks match per step — the on-device confirmation of the
    `clip_grad_norm` fix."""
    if os.environ.get("SOM_PERRANK_GNORM") == "1" and grad_norm is not None:
        print(f"PERRANK step={step} rank={_this_rank()} gnorm={grad_norm:.8f}",
              flush=True)


def _log_top_grad_norms(model, step: int, log) -> None:
    """Name the five params dominating the gradient norm (steps 1-3 only)."""
    norms = []
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
        norms.append((float(g.detach().float().norm()), n))
    norms.sort(reverse=True)
    log(f"fit: diag TOP5 step {step}: " + "; ".join(
        f"{n}={v:.3e}" for v, n in norms[:5]))


_REPL_DRIFT_WATCH = ("patchify_proj.weight", "proj_out.weight",
                     "structural.role_embed.weight", "structural.modality_embed.weight")


def _repl_drift_diag(model, step: int) -> None:
    """TP-REPLICATED PARAMETER DRIFT diagnostic (env SOM_REPL_DRIFT=N, every N
    steps). A small (<2.5%) total_norm residual between tp ranks traces to
    TP-replicated params' grads not being bit-identical across tp ranks under
    bf16 collectives — which means these params take a slightly different
    optimizer step per tp rank and slowly DRIFT. This prints each rank's fp32
    norm of a few replicated params AFTER the step; a post-hoc
    `grep REPLDRIFT | group-by(step,param,rank%tp)` shows whether the
    tp-position spread GROWS with step (accumulating, must fix) or stays at bf16
    noise (harmless). Replicated params are Replicate-placed DTensors under TP
    (NOT plain tensors — the original bug skipped them entirely); take each
    rank's local copy — if they drift, the local norms differ."""
    n = int(os.environ.get("SOM_REPL_DRIFT", "0") or "0")
    if n <= 0 or step % n != 0:
        return
    rk = _this_rank()
    params = dict(model.named_parameters())
    for wn in _REPL_DRIFT_WATCH:
        p = params.get(wn)
        if p is None:
            continue
        if isinstance(p, DTensor):
            if not all(getattr(pl, "is_replicate", lambda: False)()
                       for pl in p.placements):
                continue      # a Shard placement is not a replicated param
            t = p.to_local()
        else:
            t = p
        nrm = float(t.detach().float().norm())
        print(f"REPLDRIFT step={step} rank={rk} param={wn} norm={nrm:.10f}",
              flush=True)


# ------------------------------------------------------------------ opt-in step profiler
_STEP_PROF = bool(os.environ.get("OMNI_STEP_PROF"))


class _Prof:
    """Opt-in (``OMNI_STEP_PROF=1``) per-phase wall clock of one optimizer step: a device sync at every mark,
    so each phase is charged the device work it launched (forward incl. FSDP all-gathers, backward incl.
    reduce-scatters + checkpoint recompute). ``OMNI_STEP_PROF_COLL=1`` additionally wraps the FSDP2
    collectives with syncs (removes their overlap: the compute remainder becomes an upper bound and the
    collective sum a lower bound of the un-overlapped cost). Rank 0 logs its own times and the max over
    ranks. Off by default because the synchronization costs throughput."""

    def __init__(self, device, rank: int) -> None:
        self.on = _STEP_PROF and str(device).startswith("neuron")
        self.rank = rank
        self.phases: dict[str, float] = {}
        self.coll: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.t = time.perf_counter()
        if self.on and os.environ.get("OMNI_STEP_PROF_COLL"):
            self._install_collective_timers()

    def mark(self, tag: str) -> None:
        if not self.on:
            return
        torch.neuron.synchronize()  # type: ignore[attr-defined]
        now = time.perf_counter()
        self.phases[tag] = self.phases.get(tag, 0.0) + (now - self.t)
        self.t = now

    def _install_collective_timers(self) -> None:
        import torch.distributed as dist  # noqa: PLC0415
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives as C  # noqa: PLC0415
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group as PG  # noqa: PLC0415
        prof = self

        def timed(name, fn):
            def wrapped(*a, **k):
                torch.neuron.synchronize()  # type: ignore[attr-defined]
                t0 = time.perf_counter()
                out = fn(*a, **k)
                torch.neuron.synchronize()  # type: ignore[attr-defined]
                prof.coll[name] = prof.coll.get(name, 0.0) + (time.perf_counter() - t0)
                prof.calls[name] = prof.calls.get(name, 0) + 1
                return out
            return wrapped
        PG.foreach_all_gather = timed("ag", PG.foreach_all_gather)
        PG.foreach_all_gather_copy_out = timed("ag-copy-out", PG.foreach_all_gather_copy_out)
        C.foreach_reduce_scatter_copy_in = timed("rs-copy-in", C.foreach_reduce_scatter_copy_in)
        dist.reduce_scatter_tensor = timed("rs", dist.reduce_scatter_tensor)
        dist.all_gather_into_tensor = timed("ag-into", dist.all_gather_into_tensor)

    def flush(self, step: int, log) -> None:
        if not self.on:
            return
        import torch.distributed as dist  # noqa: PLC0415
        keys = sorted(self.phases)
        mine = torch.tensor([self.phases[k] for k in keys], dtype=torch.float32)
        mx = mine.clone()
        if dist.is_available() and dist.is_initialized():
            d = mx.to("neuron")            # the Neuron process group reduces device tensors only
            dist.all_reduce(d, op=dist.ReduceOp.MAX)
            mx = d.cpu()
        if self.rank == 0:
            tot = float(mine.sum())
            parts = " | ".join(f"{k} {float(mine[i]):.2f}s ({100*float(mine[i])/max(tot,1e-9):.0f}%, max {float(mx[i]):.2f})" for i, k in enumerate(keys))
            log(f"PROF step {step}: total {tot:.2f}s :: {parts}")
            if self.coll:
                log("PROF coll: " + " | ".join(f"{k} {v:.2f}s/{self.calls[k]} calls" for k, v in sorted(self.coll.items())))
        self.phases.clear(); self.coll.clear(); self.calls.clear()
        self.t = time.perf_counter()


# ------------------------------------------------------------------ fit loop
class _OneSyncAdamW(torch.optim.AdamW):
    """AdamW with ``foreach=True`` (multi-tensor kernels) and ONE device sync after the step. Groups must not mix
    DTensor and plain tensors. One-core: 126 ms vs 1,324 ms single-tensor for a 662-tensor rank; CPU bitwise-equal."""

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D102
        super().step(closure)
        if hasattr(torch, "neuron"):
            torch.neuron.synchronize()  # type: ignore[attr-defined]
        return None


class _FlatAdamW(torch.optim.Optimizer):
    """AdamW whose per-step math runs on flat fp32 buffers instead of a list of ~1,400 shards.

    A flat buffer reduces the overhead of launching kernels for each parameter: ``torch.optim.AdamW(foreach=True)``
    339 ms; one ``_foreach_add_`` over the list 16 ms (per-tensor launch cost); the same AdamW on a single flat tensor
    34 ms. Two Neuron facts shape the design:
      * elementwise kernels on a tensor whose numel is NOT a multiple of 128 take a 30-90x slower path
        (32Mi elements: addcdiv_ 1.8 ms; 32Mi+1: 157 ms) -> every flat region is padded to a multiple of 4096;
      * three whole-group temporaries OOM at the 21 GB/core peak -> the group is processed in chunks of
        <= ``OMNI_FLAT_CHUNK`` elements (param boundaries), through two persistent chunk buffers (g, w).
    Per chunk: ``_foreach_copy_`` the grads and params into the padded buffers, run torch's single-tensor AdamW op
    sequence (mul_ / lerp_ / mul_+addcmul_ / sqrt / div_ / add_ / addcdiv_ -- same ops, same order, same fp32), and
    ``_foreach_copy_`` the result back into the shards. exp_avg / exp_avg_sq live permanently in flat (padded)
    buffers; ``state[p]`` holds per-param VIEWS into them, so ``state_dict()`` / ``latest.pt`` look exactly like the
    foreach mode's (local shards) and either mode's checkpoint resumes under the other. Groups must not mix DTensor
    and plain tensors (same split as foreach). One device sync after the step. Params whose ``grad`` is None are
    skipped like torch.optim.AdamW does (their m/v and value are left untouched; only the group-shared step counter
    still advances -- the one residual difference to torch's per-param step)."""

    _CHUNK = int(os.environ.get("OMNI_FLAT_CHUNK", str(32 * 1024 * 1024)))   # elements per chunk (128 MB fp32)
    _PAD = 4096

    def __init__(self, params, lr: float, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self._flat: dict[int, dict] = {}
        self._dirty = True

    @staticmethod
    def _local(t):
        return t.to_local() if hasattr(t, "to_local") else t

    @classmethod
    def _padded(cls, n: int) -> int:
        return -(-n // cls._PAD) * cls._PAD

    def _ensure_flat(self, gi: int, group: dict) -> dict:
        ps = group["params"]
        F = self._flat.get(gi)
        if F is not None and not self._dirty and F["n_params"] == len(ps):
            return F
        locs = [self._local(p) for p in ps]
        sizes = [t.numel() for t in locs]
        # chunks of <= _CHUNK elements on param boundaries; each chunk's flat region is padded to _PAD
        chunks, i0, acc = [], 0, 0
        for i, sz in enumerate(sizes):
            if acc and acc + sz > self._CHUNK:
                chunks.append((i0, i, acc)); i0, acc = i, 0
            acc += sz
        chunks.append((i0, len(sizes), acc))
        regions, off = [], 0                          # (i0, i1, n, off, n_pad)
        for i0, i1, n in chunks:
            regions.append((i0, i1, n, off, self._padded(n))); off += self._padded(n)
        total = off
        dev = locs[0].device if locs else torch.device("cpu")
        m = torch.zeros(total, dtype=torch.float32, device=dev)
        v = torch.zeros(total, dtype=torch.float32, device=dev)
        step = 0.0
        for i0, i1, n, off, _ in regions:
            o = off
            for p, t, sz in zip(ps[i0:i1], locs[i0:i1], sizes[i0:i1]):
                st = self.state[p]
                if "exp_avg" in st:            # resumed / cross-mode state: seed the flat buffers from it
                    m[o:o + sz].copy_(self._local(st["exp_avg"]).reshape(-1).to(torch.float32))
                    v[o:o + sz].copy_(self._local(st["exp_avg_sq"]).reshape(-1).to(torch.float32))
                    step = float(st["step"]) if "step" in st else step
                st["exp_avg"] = m[o:o + sz].view_as(t)
                st["exp_avg_sq"] = v[o:o + sz].view_as(t)
                o += sz
        step_t = torch.tensor(step, dtype=torch.float32)
        for p in ps:
            self.state[p]["step"] = step_t
        maxpad = max(r[4] for r in regions)
        F = dict(n_params=len(ps), m=m, v=v, sizes=sizes, regions=regions, step=step_t,
                 g=torch.zeros(maxpad, dtype=torch.float32, device=dev),
                 w=torch.zeros(maxpad, dtype=torch.float32, device=dev))
        self._flat[gi] = F
        if all(k in self._flat for k in range(len(self.param_groups)) if self.param_groups[k]["params"]):
            self._dirty = False
        return F

    def load_state_dict(self, state_dict):  # noqa: D102
        super().load_state_dict(state_dict)
        self._dirty = True   # per-param state was replaced by copies -> re-flatten on the next step

    @staticmethod
    def _views(buf, start, tensors):
        out, o = [], start
        for t in tensors:
            out.append(buf[o:o + t.numel()].view_as(t)); o += t.numel()
        return out

    @torch.no_grad()
    def step(self, closure=None):  # noqa: D102
        for gi, group in enumerate(self.param_groups):
            ps = group["params"]
            if not ps:
                continue
            F = self._ensure_flat(gi, group)
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            F["step"] += 1
            t = float(F["step"])
            step_size = lr / (1 - b1 ** t)
            bc2_sqrt = math.sqrt(1 - b2 ** t)
            m, v, g, w = F["m"], F["v"], F["g"], F["w"]
            for i0, i1, n, off, n_pad in F["regions"]:
                cl = [self._local(p) for p in ps[i0:i1]]
                grads = [self._local(p.grad) if p.grad is not None else torch.zeros_like(tl)
                         for p, tl in zip(ps[i0:i1], cl)]
                # torch.optim.AdamW SKIPS a param whose grad is None (no decay, no moment update, no step);
                # the flat update runs on the whole region, so for those params (including the 48
                # blocks' attn2.* / prompt_scale_shift_table / prompt_adaln on every text-dropout step) snapshot
                # their m/v slices now and restore them -- and leave the param itself untouched -- below.
                none_idx = [j for j, p in enumerate(ps[i0:i1]) if p.grad is None]
                gc, wc, mc, vc = g[:n_pad], w[:n_pad], m[off:off + n_pad], v[off:off + n_pad]
                if none_idx:
                    mv_, vv_ = self._views(mc, 0, cl), self._views(vc, 0, cl)
                    saved = [(mv_[j].clone(), vv_[j].clone()) for j in none_idx]
                torch._foreach_copy_(self._views(gc, 0, cl), grads)
                torch._foreach_copy_(self._views(wc, 0, cl), cl)
                # == torch.optim.adamw._single_tensor_adam (no amsgrad, not capturable, not maximize); the pad
                # tail stays 0 (g=0 -> m,v=0 -> denom=eps -> update 0).
                wc.mul_(1 - lr * wd)
                mc.lerp_(gc, 1 - b1)
                vc.mul_(b2).addcmul_(gc, gc, value=1 - b2)
                torch.sqrt(vc, out=gc)                  # gc is dead from here: reuse it as the denominator
                gc.div_(bc2_sqrt).add_(eps)
                wc.addcdiv_(mc, gc, value=-step_size)
                if none_idx:
                    for j, (sm, sv) in zip(none_idx, saved):
                        mv_[j].copy_(sm); vv_[j].copy_(sv)
                    keep = [j for j in range(len(cl)) if j not in set(none_idx)]
                    wv_ = self._views(wc, 0, cl)
                    if keep:
                        torch._foreach_copy_([cl[j] for j in keep], [wv_[j] for j in keep])
                else:
                    torch._foreach_copy_(cl, self._views(wc, 0, cl))
        if hasattr(torch, "neuron"):
            torch.neuron.synchronize()  # type: ignore[attr-defined]
        return None


def fit(
    model, batches, cfg: TrainingConfig | None = None, *,
    steps: int | None = None, lr: float | None = None,
    sigma_kind: str | None = None, text_dropout_p: float | None = None,
    device=None, generator: torch.Generator | None = None,
    log=print, resume: bool = True, consolidate_only: bool = False,
    # Optional frozen text connector, applied per step (see
    # model/text_refine.py). Injected rather than read from cfg because it is
    # configured on ModelConfig.text_refine + vae.checkpoint_path, neither of
    # which TrainingConfig carries. None = legacy behaviour (no connector).
    text_refiner=None,
    # Where `consolidated_stepNNNNNN.safetensors` goes. None = `cfg.ckpt_dir`.
    # Under a sharded run cli.py gives every rank its own `<dir>/rankNN`
    # ckpt_dir and passes the user's `<dir>` here, so the one consolidated
    # file lands beside the rank dirs instead of inside rank 0's.
    consolidated_dir: str | Path | None = None,
):
    """Train `model` on a stream of ``PackedBatch``es (data/packing.collate
    output; context/context_mask None for the unconditioned case), driven by a
    `TrainingConfig` (default-constructed when None; the explicit kwargs
    override the matching cfg fields, keeping smoke-test calls terse).

    Yields ``(step, loss)`` once per OPTIMIZER step (loss = fp32 mean over the
    step's `grad_accum` micro-batches). With `cfg.ckpt_dir` set, writes
    `latest.pt` + `step_XXXXXXXX.pt` every `save_every` steps and once at the
    end; `resume=True` picks up from `latest.pt` when present (step counter,
    optimizer, schedule, RNG and the sampler's epoch/cursor when it has
    `state_dict`, see module docstring). The model must already be on its
    device."""
    cfg = cfg or TrainingConfig()
    steps = steps if steps is not None else cfg.max_steps
    lr = lr if lr is not None else cfg.lr
    sigma_kind = sigma_kind if sigma_kind is not None else cfg.sigma_kind
    text_dropout_p = (text_dropout_p if text_dropout_p is not None
                      else cfg.text_dropout_p)
    dtype = DTYPES[cfg.dtype]

    # Batch tensors are produced on CPU by the dataloader; move them to the model's
    # device each step. Derive it from a param (DTensor -> its local shard device).
    if device is None:
        p = next(model.parameters())
        device = p.to_local().device if hasattr(p, "to_local") else p.device

    if dtype != torch.float32 and not getattr(model, "_fsdp_mp_active", False):
        # Under FSDP2 mixed precision (option 4) the sharded params are fp32
        # MASTERS and FSDP makes the bf16 working copies — casting here would
        # silently turn the optimizer state back to pure bf16 (a confirmed
        # divergence cause). apply_fsdp2 sets the tag.
        model.to(dtype)
        log(f"fit: WARNING pure-{cfg.dtype} training — no FSDP2 mixed precision "
            f"is active (parallel.fsdp == 1 or fsdp_mixed_precision off), so the "
            f"parameters AND the AdamW moments are {cfg.dtype}; ~1e-4 lr updates on "
            f"~1e-2 weights round away at bf16 resolution (a confirmed divergence "
            f"cause). For fp32 masters run with parallel.fsdp > 1 (FSDP2 "
            f"MixedPrecisionPolicy) or set training.dtype: float32.")
    if cfg.gradient_checkpointing and hasattr(model, "set_gradient_checkpointing"):
        model.set_gradient_checkpointing(True)

    # ---- optimizer + schedule ------------------------------------------------
    # The structural.* tags are zero-init, so they start with no effect and a
    # uniform LR needs many steps to reach a useful magnitude (measured:
    # per-element std ~0.10 after ~1500 AdamW steps at 1e-4).
    # Give them their own AdamW group at struct_lr_mult x the body LR; LambdaLR
    # scales each group by the same warmup/cosine multiplier, so the ratio holds.
    #
    # NOTE the hazard: these tags are added UNGATED straight into the hidden
    # state, and AdamW's step size is ~lr regardless of gradient magnitude, so
    # this group moves at struct_lr_mult x lr per step no matter what. At lr 2e-4
    # that is 8e-3. `max_grad_norm` clips over ALL params jointly and cannot bound
    # one group's relative step. From-scratch runs are documented to diverge at
    # warmup end with 40x. There is NO DEFAULT: the multiplier must be stated in
    # the config, so nobody inherits a known-hazardous value by omission.
    struct_lr_mult = getattr(cfg, "struct_lr_mult", None)
    if struct_lr_mult is None:
        struct_lr_mult = 1.0            # opt-in, never inherited by omission
        log("fit: training.struct_lr_mult unset -> 1.0 (no boost on "
            "structural.* ). Set it explicitly; 40.0 reproduces the warm-start "
            "runs and is documented to diverge at warmup end from scratch.")
    struct_params, body_params = [], []
    for _n, _pr in model.named_parameters():
        # ANCHORED prefix, not a substring test: an unanchored `"structural." in
        # _n` would silently pull in any future param whose dotted name contains
        # `structural.` anywhere (e.g. `blocks.0.structural_adapter.weight`).
        (struct_params if _n.startswith("structural.") else body_params).append(_pr)
    _opt_mode = getattr(cfg, "optimizer_mode", "plain")
    _group_kinds: list[str] = []  # "body" | "struct" per optimizer group (drives the per-group LR lambdas)
    if _opt_mode in ("foreach", "flat"):
        # foreach kernels reject a list mixing DTensor (TP-sharded) and plain tensors -> separate groups.
        def _split(ps):
            dt = [p for p in ps if hasattr(p, "to_local")]
            pl = [p for p in ps if not hasattr(p, "to_local")]
            return [g for g in (dt, pl) if g]
        groups = []
        for g in _split(body_params):
            groups.append({"params": g, "lr": lr}); _group_kinds.append("body")
        for g in _split(struct_params):
            groups.append({"params": g, "lr": lr * struct_lr_mult}); _group_kinds.append("struct")
        if _opt_mode == "flat":
            opt = _FlatAdamW(groups, lr=lr, betas=cfg.betas, weight_decay=cfg.weight_decay)
            log(f"fit: optimizer_mode=flat ({len(groups)} groups, DTensor/plain split; AdamW on one flat buffer per group)")
        else:
            opt = _OneSyncAdamW(groups, lr=lr, betas=cfg.betas,
                                weight_decay=cfg.weight_decay, foreach=True)
            log(f"fit: optimizer_mode=foreach ({len(groups)} groups, DTensor/plain split; one sync per step)")
    elif _opt_mode == "plain":
        groups = [{"params": body_params, "lr": lr}]; _group_kinds.append("body")
        if struct_params:
            groups.append({"params": struct_params, "lr": lr * struct_lr_mult}); _group_kinds.append("struct")
        # foreach=False: mixed plain/DTensor params under TP reject the foreach path.
        opt = torch.optim.AdamW(groups, lr=lr, betas=cfg.betas,
                                weight_decay=cfg.weight_decay, foreach=False)
    else:
        raise ValueError(f"training.optimizer_mode {_opt_mode!r}: plain | foreach | flat")
    # Per-group lambdas: the body follows warmup/cosine alone, the structural
    # group additionally fades its boost back to 1x over
    # [struct_decay_start, struct_decay_end). Unset -> no fade (byte-identical
    # to the pre-fade behaviour).
    _sd_start = getattr(cfg, "struct_decay_start", None)
    _sd_end = getattr(cfg, "struct_decay_end", None)
    # Schedule continuation (resume_data_step runs): evaluate the cosine at
    # (step + offset) against the PARENT total (offset + max_steps), and lay a
    # short re-warm ramp on top (fresh Adam moments). Offset 0 / rewarm 0 keeps
    # every earlier run byte-identical.
    _lr_off = int(getattr(cfg, "lr_schedule_offset", 0) or 0)
    _rewarm = int(getattr(cfg, "resume_rewarm_steps", 0) or 0)
    _total = _lr_off + steps

    def _sched_mult(s: int) -> float:
        m = _warmup_cosine(s + _lr_off, cfg.warmup_steps, _total)
        if _rewarm > 0:
            m *= min((s + 1) / _rewarm, 1.0)
        return m
    if _lr_off or _rewarm:
        log(f"fit: lr schedule offset {_lr_off} (total {_total}), "
            f"rewarm {_rewarm} steps")
    _skip_thresh0 = getattr(cfg, "skip_step_grad_norm", None)
    _skip_start0 = getattr(cfg, "skip_step_start", None)
    if _skip_start0 is None:
        _skip_start0 = cfg.warmup_steps
    log(f"fit: skip-step guard "
        + (f"threshold {_skip_thresh0} armed from GLOBAL step {_skip_start0} "
           f"(this run starts at global step {_lr_off})" if _skip_thresh0 is not None else "OFF"))
    _struct_lam = _sched_mult
    if struct_params:
        if _sd_start is not None and _sd_end is not None and struct_lr_mult > 1.0:
            log(f"fit: structural LR boost fades {struct_lr_mult}x -> 1x over "
                f"steps {_sd_start}..{_sd_end}")
            _struct_lam = (lambda s: _sched_mult(s)
                           * _struct_decay(s + _lr_off, _sd_start, _sd_end, struct_lr_mult))   # GLOBAL step (audit A4)
    # one lambda per optimizer group (plain: [body, struct?]; foreach: the DTensor/plain split of each)
    _lams = [_struct_lam if k == "struct" else _sched_mult for k in _group_kinds]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lams)

    # ---- per-run state --------------------------------------------------------
    # CONSTANT-LENGTH noise draw: keeps the shared seeded generator's draw count
    # independent of T, which is what makes variable-length (bucketed) batches
    # legal under dp>1 + text_dropout_p>0. None/0 -> the previous
    # behaviour (byte-identical). See model/diffusion.GaussianNoiser.
    _t_max = getattr(cfg, "noise_draw_t_max", None)
    noiser = GaussianNoiser(generator, t_max=_t_max)
    if _t_max:
        log(f"fit: noise draw pinned to T={_t_max} (constant draw count -> "
            f"per-rank RNG lockstep at variable T)")
    # Manual-TP-shard state for `clip_grad_norm` — discovered once (walking the
    # module tree per step would be wasteful). See that function's docstring.
    _tp_group, _tp_shard_ids = tp_shard_state(model)

    # SP gradient reduction state. `install_sp_self_attention` records the mesh on
    # the model as `_sp_mesh`; when SP is in use every parameter gradient must be
    # MEAN-reduced over the SP group after backward and BEFORE the clip, because
    # each SP rank differentiates the full (replicated) loss. See
    # `parallel.sp.reduce_sp_grads` for the derivation. None -> SP not in use.
    _sp_mesh = getattr(getattr(model, "_orig_mod", model), "_sp_mesh", None)

    # ---- resume ----------------------------------------------------------
    start_step, nan_skips, spike_skips = 0, 0, 0
    ckpt_dir = Path(cfg.ckpt_dir) if cfg.ckpt_dir else None
    cons_dir = Path(consolidated_dir) if consolidated_dir is not None else ckpt_dir
    latest = _base.restore_path()
    recovery_state = {}
    # The data-stream position lives on the sampler (`WeightedResumableSampler`
    # in data/even_sampling.py exposes step/state_dict/load_state_dict; `fit`
    # advances it per micro-batch and saves/restores it); a stock DataLoader /
    # one-shot iterator has none and its stream restarts.
    sampler = getattr(batches, "sampler", None)
    _base.initialize(locals())
    if resume and latest is not None and latest.exists():
        for _base_wave in _base.restore_waves():
            if _base_wave:
                ck = torch.load(latest, map_location="cpu", mmap=True, weights_only=True)
                _base.validate_loaded(locals(), ck)
                # Per-rank checkpoints hold LOCAL shards; re-lift them onto the live
                # params' mesh/placements (model AND optimizer state) before loading.
                relift_local_shards(ck, model, opt)
                model.load_state_dict(ck["model"])
                # GROUP-LR RESUME POLICY:
                # torch restores per-group lr (opt.load) and scheduler base_lrs
                # (sched.load) FROM THE CHECKPOINT, which silently resurrects the old
                # struct boost after the config changed (mult 10 rode back in and
                # defeated `struct_lr_mult: 1.0`). The CURRENT config is the authority
                # on group lrs: capture them from the just-constructed groups and
                # reimpose after both loads. Byte-identical when the config is
                # unchanged.
                # BASE lrs from the CONFIG'S INTENT, not from live param groups:
                # LambdaLR's constructor already ran step(0), so groups carry
                # base*lambda(0) (= lr/warmup — reading them here poisoned base_lrs
                # down to 2e-7 on the first attempt).
                # One entry per optimizer group, from the SAME kind list that built the
                # groups — under optimizer_mode=foreach the body (and struct) split into
                # DTensor/plain groups, so "[body, struct?]" by group count is wrong
                # there (it would put the struct multiplier on the plain-body group and
                # leave any 3rd/4th group at the checkpoint's lr).
                _cfg_group_lrs = [lr * struct_lr_mult if k == "struct" else lr
                                  for k in _group_kinds]
                if len(ck["opt"].get("param_groups", [])) != len(opt.param_groups):
                    raise RuntimeError(
                        f"resume: checkpoint has {len(ck['opt'].get('param_groups', []))} "
                        f"optimizer groups but this run built {len(opt.param_groups)} "
                        f"(training.optimizer_mode={_opt_mode!r}) — a plain-mode latest.pt "
                        "cannot be resumed under foreach or vice versa; resume with the "
                        "checkpoint's optimizer_mode, or warm-start from its consolidated file.")
                opt.load_state_dict(ck["opt"])
                sched.load_state_dict(ck["sched"])
                if list(getattr(sched, "base_lrs", [])) != _cfg_group_lrs:
                    log(f"fit: resume group-lr override — checkpoint base_lrs "
                        f"{list(sched.base_lrs)} -> config {_cfg_group_lrs}")
                    sched.base_lrs = list(_cfg_group_lrs)
                    # LambdaLR only recomputes group lrs at the NEXT sched.step(), and
                    # the first resumed opt.step() runs before it. Write the SCHEDULED
                    # value (base * lambda at the restored step) now, not the raw base:
                    # the raw base made the first resumed step run at peak lr (20x at
                    # warmup step 4; 1.02x-159x at the shipped save points).
                    _at = int(sched.last_epoch)
                    for _g, _lr, _lam in zip(opt.param_groups, _cfg_group_lrs, _lams):
                        _g["initial_lr"] = _lr
                        _g["lr"] = _lr * _lam(_at)
                start_step, nan_skips = ck["step"], ck.get("nan_skips", 0)
                spike_skips = ck.get("spike_skips", 0)
                if ck.get("sampler") is not None and hasattr(sampler, "load_state_dict"):
                    sampler.load_state_dict(ck["sampler"])      # before the first next()
                    log(f"fit: sampler state restored {ck['sampler']}")
                torch.set_rng_state(ck["rng"])
                if generator is not None and ck.get("generator_rng") is not None:
                    generator.set_state(ck["generator_rng"])
                saved_cfg = ck.get("cfg", {})
                cur_cfg = dataclasses.asdict(cfg)
                diff = {k for k in cur_cfg if saved_cfg.get(k) != cur_cfg[k]}
                if diff:
                    log(f"fit: resume config drift on {sorted(diff)} (checkpoint kept)")
                log(f"fit: resumed from {latest} at step {start_step}")
                recovery_state = _base.restore_extra(locals(), ck)
                del ck
                _base.collect_garbage()

    def save(step: int) -> None:
        _base.incomplete_boundary(step)

    # ---- loop ------------------------------------------------------------
    model.train()
    stream = _stream(batches)
    consecutive_nan = recovery_state.get("consecutive_nan", 0)
    consecutive_spikes = recovery_state.get("consecutive_spikes", 0)
    # Per-window loss: accumulate ON DEVICE, all-reduce + host-sync ONCE per
    # log_every window (not one all-reduce + .item() per optimizer step).
    window_loss_sum: torch.Tensor | None = None
    window_n = 0
    window_gnorms: list[float] = []
    window_spread = 0.0          # max over the window of (max-min) per-rank pre-clip norm (audit A1 tripwire)
    t0 = time.perf_counter()
    step = start_step
    try:
        _prof = _Prof(device, _this_rank())
        import collections as _collections
        _refine_cache_n = int(getattr(cfg, "text_refine_cache", 0) or 0)
        _refine_cache: "_collections.OrderedDict" = _collections.OrderedDict()
        _refine_hits = _refine_calls = 0
        # Task-dispatched auxiliary loss: None unless `cfg.task_loss` (then every `training_step` call gets it).
        from omni_reason_training.core.task_losses import TaskLoss  # noqa: PLC0415
        _task_loss = TaskLoss.from_config(cfg)
        _tl_metrics: dict = {}
        _tl_base_sum = _tl_aux_sum = None
        if _task_loss is not None:
            log(f"fit: {_task_loss.describe()} — the logged `loss` stays the BASE flow-matching loss; `aux` is the added term")
        for step in range(start_step, steps):
            _base.before(locals())
            _prof.t = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            micro_losses = []
            _tl_micro: list = []
            while len(micro_losses) < cfg.grad_accum:
                try:
                    _base.load_start()
                    batch = next(stream)
                except StopIteration:
                    if micro_losses:      # partial window at stream end: use it
                        break
                    log(f"fit: data stream exhausted at step {step}")
                    save(step)
                    return
                _base.prepare_batch(batch, text_refiner, dtype, device)
                _cast_batch_(batch, dtype, device)   # move to device (+cast content)
                _base.load_end()
                # Data-stream position: the sampler counts samples consumed
                # GLOBALLY (all dp ranks x local batch), and knows its own dp
                # (`world_size`). Advance it per micro-batch, skipped or not —
                # the batch has left the stream either way. Reaching the epoch
                # end wraps to (epoch+1, 0), the same state `_stream`'s
                # set_epoch sets at the rollover, so the two compose.
                if hasattr(sampler, "step"):
                    sampler.step(getattr(sampler, "world_size", 1) * batch.tokens.shape[0])
                _prof.mark("data+cast")
                # Apply the frozen 8-layer text connector per step — the same
                # pass the DiT weights were trained against. Our stored conditions
                # are feature-extractor output; the DiT's
                # attn2 was trained against CONNECTOR output, so this closes
                # that mismatch. Frozen + no-grad input => pure forward, ~1.3% of
                # step time. Returns context_mask=None (mask consumed), which
                # makes model.text_pad a pass-through. TO REVERT: model.text_refine
                # = "none" in the config; this block then no-ops.
                _ctx, _ctx_mask = batch.context, batch.context_mask
                if text_refiner is not None and _ctx is not None and not getattr(batch, "connector_ready", False):
                    _ck = (tuple(batch.text_keys) if _refine_cache_n > 0 and batch.text_keys
                           and all(k is not None for k in batch.text_keys) else None)
                    if _ck is not None and _ck in _refine_cache:
                        _ctx, _ctx_mask = _refine_cache[_ck]
                        _refine_cache.move_to_end(_ck); _refine_hits += 1
                    else:
                        _ctx, _ctx_mask = text_refiner(_ctx, _ctx_mask)
                        if _ck is not None:
                            _refine_cache[_ck] = (_ctx.detach(), _ctx_mask)
                            if len(_refine_cache) > _refine_cache_n:
                                _refine_cache.popitem(last=False)
                    _refine_calls += 1
                _prof.mark("text-refiner(cpu)")
                _base.observe_training_input(locals())
                loss = training_step(
                    model, batch.tokens, batch.positions, batch.denoise_mask,
                    noiser=noiser, sigma_kind=sigma_kind,
                    sigma_alpha_low=cfg.sigma_bimodal_alpha_low,
                    mask=batch.attention_mask,
                    context=_ctx, context_mask=_ctx_mask,
                    roles=batch.roles, role_position_ids=batch.role_position_ids,
                    alignments=batch.alignments, modality_ids=batch.modality_ids,
                    bounds=(None if batch.bound_min is None
                            else (batch.bound_min, batch.bound_max)),
                    text_dropout_p=text_dropout_p, generator=generator,
                    **({} if _task_loss is None else dict(
                        task_loss=_task_loss, aux_kinds=getattr(batch, "aux_kinds", None),
                        aux_mask=getattr(batch, "aux_mask", None),
                        target_shapes=getattr(batch, "target_shapes", None), metrics=_tl_metrics)),
                )
                # Collective guard BEFORE backward: grads stay clean, ranks stay
                # in lockstep (see _all_ranks_finite).
                _prof.mark("forward")
                if not _all_ranks_finite(loss):
                    _base.nonfinite_loss(locals())
                    nan_skips += 1
                    consecutive_nan += 1
                    log(f"fit: non-finite loss at step {step} — micro-batch "
                        f"skipped ({nan_skips} total)")
                    if consecutive_nan >= _NAN_SKIP_LIMIT:
                        save(step)
                        raise RuntimeError(
                            f"fit: {consecutive_nan} consecutive non-finite "
                            f"losses — aborting (checkpoint written)")
                    continue
                consecutive_nan = 0
                _prof.mark("finite-allreduce")
                (loss / cfg.grad_accum).backward()
                _prof.mark("backward")
                micro_losses.append(loss.detach())
                if _task_loss is not None and "base" in _tl_metrics:
                    _tl_micro.append((_tl_metrics.pop("base"), _tl_metrics.pop("aux")))

            # Sequence parallel: every SP rank differentiates the FULL replicated
            # loss, so `_AllGatherSeq.backward`'s reduce_scatter injects a factor
            # `sp` at the shard boundary. MEAN-reduce over the SP group here —
            # after all grad_accum micro-batches, before the clip, so the clip
            # sees the true global norm and every rank agrees on `coef`.
            if _sp_mesh is not None:
                from omni_reason.parallel.sp import reduce_sp_grads  # noqa: PLC0415
                reduce_sp_grads(model, _sp_mesh)

            _base.before_clip(locals())
            grad_norm = None
            _prof.mark("sp-grad-sync")
            if cfg.max_grad_norm > 0:
                grad_norm = clip_grad_norm(model.parameters(), cfg.max_grad_norm,
                                           _tp_group, _tp_shard_ids)
                _prof.mark("clip")
                _perrank_gnorm_diag(step, grad_norm)
                if 1 <= step <= 3:   # name the params dominating the norm
                    _log_top_grad_norms(model, step, log)
            # A finite loss does NOT imply finite grads (bf16 backward can
            # overflow); a NaN norm makes the clip coef NaN, which silently
            # skips rescaling and lets opt.step() poison the weights. Skip the
            # step instead — one spike must not kill the run.
            # SKIP-STEP guard: a spike step is REFUSED, not clipped.
            # The decision uses the pre-clip global norm, which is IDENTICAL on
            # every rank (clip_grad_norm MAX-reduces it over WORLD), so
            # all 64 ranks skip together — no collective desync. Inactive during warmup unless
            # `skip_step_start` says otherwise (an explicit 0 arms it at once).
            _skip_thresh = getattr(cfg, "skip_step_grad_norm", None)
            _skip_start = getattr(cfg, "skip_step_start", None)
            if _skip_start is None:
                _skip_start = cfg.warmup_steps
            # Global step: on a crash-resume (`lr_schedule_offset` N) the local
            # counter restarts at 0 while the schedule is already at N -- comparing the local step left
            # the guard OFF for the child's first `skip_step_start` steps, exactly the fresh-Adam-moments
            # window it exists for.
            _spike = (_skip_thresh is not None and grad_norm is not None
                      and step + _lr_off >= _skip_start and grad_norm > _skip_thresh)
            if grad_norm is not None and not math.isfinite(grad_norm):
                opt.zero_grad(set_to_none=True)
                log(f"fit: non-finite grad norm at step {step} — "
                    f"optimizer step skipped")
            elif _spike:
                opt.zero_grad(set_to_none=True)
                spike_skips += 1
                consecutive_spikes += 1
                log(f"fit: SKIP step {step} — grad norm {grad_norm:.3f} > "
                    f"{_skip_thresh} ({spike_skips} skipped total, "
                    f"{consecutive_spikes} consecutive)")
                # A sustained spike storm (a terminal divergence) used to be skipped FOREVER --
                # 64 ranks idling to max_steps and writing identical checkpoints every save. Abort instead.
                _abort_after = getattr(cfg, "skip_step_abort_after", None)
                _base.spike_abort = (_abort_after is not None and consecutive_spikes >= _abort_after)
            else:
                consecutive_spikes = 0
                _base.optimizer_step(locals())
            _prof.mark("optimizer")
            sched.step()
            _base.after_update(locals())
            _repl_drift_diag(model, step)

            step_loss = torch.stack(micro_losses).mean()
            _sl = step_loss.detach()
            if _tl_micro:   # task_loss on: the window reports the BASE loss (comparable across A/B arms) + the aux term
                _b = torch.stack([x[0] for x in _tl_micro]).mean(); _a = torch.stack([x[1] for x in _tl_micro]).mean()
                _tl_base_sum = _b if _tl_base_sum is None else _tl_base_sum + _b
                _tl_aux_sum = _a if _tl_aux_sum is None else _tl_aux_sum + _a
                _sl = _b
            window_loss_sum = _sl if window_loss_sum is None else window_loss_sum + _sl
            window_n += 1
            _prof.mark("loss-allreduce")
            _prof.flush(step, log)
            if grad_norm is not None:
                window_gnorms.append(grad_norm)
                window_spread = max(window_spread, float(getattr(clip_grad_norm, "last_spread", 0.0)))
            if cfg.log_every > 0 and (step + 1) % cfg.log_every == 0:
                dt = time.perf_counter() - t0
                # grad_norm is the PRE-clip global norm. Log it every window:
                # without it a divergence cannot be analysed after the fact. It
                # is also the tripwire for the `clip_grad_norm` TP
                # bug — under TP this value must be IDENTICAL on every rank, so a
                # per-rank diff of this field detects a recurrence immediately.
                _gn = (f"gnorm {sum(window_gnorms) / len(window_gnorms):.3f} "
                       f"max {max(window_gnorms):.3f} "
                       f"clip{sum(1 for g in window_gnorms if g > cfg.max_grad_norm)}"
                       f"/{len(window_gnorms)} spread {window_spread:.2e} "
                       f"skips {spike_skips} " if window_gnorms else "")
                mean_loss = _global_mean(window_loss_sum) / window_n  # GLOBAL mean
                if _refine_cache_n > 0 and _refine_calls:
                    log(f"fit: refiner cache {len(_refine_cache)} entries, hits {_refine_hits}/{_refine_calls}")
                _tl = ""
                if _tl_aux_sum is not None:
                    _tl = f"aux {_global_mean(_tl_aux_sum) / window_n:.4f} "
                    _tl_base_sum = _tl_aux_sum = None
                log(f"fit: step {step + 1}/{steps} "
                    f"loss {mean_loss:.4f} {_tl}"
                    f"lr {sched.get_last_lr()[0]:.2e} "
                    f"{_gn}"
                    f"{window_n / max(dt, 1e-9):.2f} steps/s")
                window_loss_sum, window_n = None, 0
                window_gnorms, window_spread, t0 = [], 0.0, time.perf_counter()
            _base_stop = _base.boundary(locals())
            yield step, step_loss
            if _base_stop:
                return
    except GeneratorExit:
        return          # consumer stopped early; periodic checkpoints already on disk
    # Final checkpoint was acknowledged at the completed-attempt boundary.     # final state (skip if the last periodic save just fired)


# ---------------------------------------------------------------------- CLI


