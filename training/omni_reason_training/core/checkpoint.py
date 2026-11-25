"""Checkpoint serialization for sharded (TP / SP / FSDP2) training.

``fit`` (``training.train``) calls ``_save_ckpt`` / ``_save_consolidated``;
``cli.py`` imports ``_save_consolidated`` for ``--consolidate``. The underscore
names are this module's public API (kept for those import sites).

Two formats:

* per-rank ``latest.pt`` / ``step_XXXXXXXX.pt`` — ``torch.save`` of the model /
  optimizer / scheduler state with every DTensor replaced by its LOCAL shard
  (``_to_saveable``; a DTensor's ProcessGroup is not picklable on Neuron), and
  re-lifted on resume by ``relift_local_shards``;
* ``consolidated_stepNNNNNN.safetensors`` — the full model gathered to rank 0
  in bf16 with canonical ``VideoDiT`` names (``_save_consolidated``), for
  inference (``--checkpoint``) and re-sharding (``--init-weights``).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist

from omni_reason.parallel import is_main_process

try:
    from torch.distributed.tensor import DTensor
except Exception:  # pragma: no cover - torch without DTensor
    DTensor = ()  # type: ignore[assignment,misc]

__all__ = ["_save_ckpt", "_save_consolidated", "link_or_copy", "relift_local_shards"]


def _to_saveable(obj):
    """Recursively replace DTensors with their LOCAL plain-tensor shard. A DTensor
    holds a reference to its DeviceMesh -> ProcessGroup, which is NOT picklable on
    Neuron ('cannot pickle ProcessGroupNeuron'), so torch.save of a sharded
    state_dict crashes. Local (not full) shard -> no collective, and matches the
    per-rank checkpoint layout. Portable/consolidated weights come from
    ``--consolidate`` (full_tensor -> safetensors) instead."""
    if isinstance(obj, DTensor):
        return obj.to_local().detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_saveable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_saveable(v) for v in obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    return obj


def _save_ckpt(path: Path, payload: dict) -> None:
    """Atomic ``torch.save`` of ``payload`` (DTensors -> local shards)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(_to_saveable(payload), tmp)
    os.replace(tmp, path)


def link_or_copy(src: Path, dst: Path) -> None:
    """Atomically make ``dst`` a second name for the file at ``src`` — a hard
    link when the filesystem allows it, a byte copy otherwise. ``fit`` writes
    ``step_XXXXXXXX.pt`` once and aliases ``latest.pt`` to it, instead of
    serializing the same multi-GB payload twice per rank per save."""
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _save_consolidated(model, out_path: Path, metadata: dict | None = None) -> None:
    """Gather the TP/SP/FSDP-sharded model into ONE bf16 .safetensors (canonical
    VideoDiT names) for portable / sharded-infer use. ``full_tensor()`` is a
    COLLECTIVE — every rank must call it per param, in order; only rank 0 writes.
    Neuron peak = one full param at a time; CPU accumulates on rank 0 only.

    ``TPRMSNorm`` (q_norm/k_norm) gains are manually TP-sharded PLAIN params —
    each rank holds a disjoint ``full_dim // tp`` slice. ``full_tensor()`` only
    gathers the FSDP (dp) mesh, NOT this manual TP shard, so without an explicit
    all-gather over the TP group the save keeps only rank-0's slice and silently
    drops the other tp-1 slices — which corrupts attention on reload (every TP
    rank then loads the same wrong slice). All-gather those gains over the TP
    group here so the checkpoint stores the full gain."""
    # ``is_main_process`` is a module-level import on purpose: a swallowed
    # ImportError that defaulted to ``main = True`` would make EVERY rank write
    # the same ``.tmp`` and race on ``os.replace``.
    main = is_main_process()
    from omni_reason.parallel.tp import TPRMSNorm  # noqa: PLC0415
    raw = getattr(model, "_orig_mod", model)
    tp_gain = {id(m.weight): m for m in raw.modules() if isinstance(m, TPRMSNorm)}
    sd = {}
    for name, p in raw.named_parameters():
        t = p.full_tensor() if hasattr(p, "full_tensor") else p.detach()
        m = tp_gain.get(id(p))
        if m is not None:                       # gather the manual TP shard
            loc = t.contiguous()
            parts = [torch.empty_like(loc) for _ in range(m.mesh.size())]
            dist.all_gather(parts, loc, group=m.mesh.get_group())
            t = torch.cat(parts, dim=0)         # tp slices -> full_dim
        if main:
            sd[name] = t.to(torch.bfloat16).cpu()
    if main:
        from safetensors.torch import save_file  # noqa: PLC0415
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(out_path) + ".tmp"
        # Stamp provenance INTO the file. Without this a consolidated checkpoint
        # cannot be identified from its own contents, only from a filename an
        # uploader chose — two step-named copies of one `consolidated_latest`
        # once shipped byte-identical under different step names. Anything reading a
        # checkpoint can now verify which step it really is.
        save_file(sd, tmp, metadata={k: str(v) for k, v in (metadata or {}).items()})
        os.replace(tmp, out_path)


def relift_local_shards(ck: dict, model, opt) -> None:
    """In place: re-wrap the LOCAL shards a per-rank ``latest.pt`` holds as
    DTensors on the live params' mesh/placements, for both ``ck["model"]`` and
    ``ck["opt"]["state"]`` — the inverse of ``_to_saveable``.

    Per-rank checkpoints store LOCAL shards (``_to_saveable`` strips DTensors
    to their local tensor — the mesh/ProcessGroup is unpicklable on Neuron).
    Loading them back into a TP/FSDP model needs each local tensor re-lifted
    onto the target param's mesh/placements. Shape/stride are passed EXPLICITLY:
    small params shard unevenly (e.g. ``scale_shift_table`` [2,4096] over fsdp16
    -> most ranks hold 0 rows) and ``from_local``'s even-sharding inference then
    computes a wrong global shape ([0,4096]) — found on the first real
    same-topology resume.

    Optimizer state: exp_avg/exp_avg_sq were saved as local shards; Adam's
    lerp_/mul_ reject a plain-state x DTensor-param mix. State indices follow
    the flat param order across groups. No-op when nothing is a DTensor."""
    params = dict(model.named_parameters())
    bufs = dict(model.named_buffers())
    msd = ck["model"]
    for k, v in list(msd.items()):
        t = params.get(k, bufs.get(k))
        if isinstance(t, DTensor) and not isinstance(v, DTensor):
            msd[k] = DTensor.from_local(
                v, t.device_mesh, t.placements, run_check=False,
                shape=t.shape, stride=t.stride())
    flat = [q for g in opt.param_groups for q in g["params"]]
    for idx, st in ck["opt"].get("state", {}).items():
        q = flat[int(idx)]
        if isinstance(q, DTensor):
            for sk, sv in list(st.items()):
                if (torch.is_tensor(sv) and sv.dim() > 0
                        and not isinstance(sv, DTensor)):
                    st[sk] = DTensor.from_local(
                        sv, q.device_mesh, q.placements, run_check=False,
                        shape=q.shape, stride=q.stride())
