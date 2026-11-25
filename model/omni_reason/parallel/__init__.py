"""Parallelism for omni-reason — TP × SP × FSDP2 for `VideoDiT`.

Native `torch.distributed` + DTensor on `device="neuron"` (gloo control plane; no
torch-xla, no neuronx_distributed). FSDP2 over the `dp` axis shards params /
grads / optimizer state; TP shards weights; SP shards activations.

Modules (see the repo README, §8 Parallelism):
  mesh   — process-group lifecycle + `validate_geometry` + `build_mesh(dp,sp,tp)`
           (inference: `build_mesh(1, sp, tp)`).
  fsdp   — FSDP2 `apply_fsdp2(model, dp_mesh)` over `VideoDiT.blocks`, `fsdp2_mp_policy`,
           per-block `compile_blocks`.
  tp     — tensor parallel (Colwise/Rowwise per block, TPRMSNorm, head patch, RoPE
           slice, `load_weights_sharded`).
  sp     — sequence parallel (token-dim shard/gather collectives,
           `install_sp_self_attention`, `reduce_sp_grads`).
  neuron_cat_patch — opt-in bit-exact `torch.cat` -> `copy_` patch of torch_neuronx.
"""

from omni_reason.parallel.fsdp import apply_fsdp2, compile_blocks, fsdp2_mp_policy
from omni_reason.parallel.mesh import (
    build_mesh,
    destroy_dist,
    init_dist,
    is_dist_initialized,
    is_main_process,
    local_rank,
    rank,
    validate_geometry,
    world_size,
)


def _axis(mesh, name: str) -> int:
    return mesh[name].size() if name in (mesh.mesh_dim_names or ()) else 1


def apply_parallel(model, mesh, mp_policy=None, reshard_after_forward=True,
                   reshard_after_forward_blocks: int | None = None,
                   forward_prefetch: int = 0, backward_prefetch: int = 0):
    """Apply TP × SP × FSDP to a VideoDiT per the mesh's axis sizes.

    Each scheme is applied ONLY when its degree > 1, so ``apply_parallel(model,
    build_mesh(1, 1, 1))`` is a complete no-op and the model stays **bit-for-bit
    the non-parallel model** — the sanity invariant: parallelism is transparent at
    degree 1. Order: TP (weights) → SP (attention + token shard) → FSDP2 (wrap).

    ``mp_policy`` (see ``parallel.fsdp.fsdp2_mp_policy``) is handed to the FSDP2
    wrap when dp > 1: fp32 master shards / bf16 compute / fp32 grad reduce. The
    caller must NOT have pre-cast the model to bf16 when passing one.

    ``reshard_after_forward`` is forwarded to ``apply_fsdp2`` (and thence to every
    ``fully_shard``). ``True`` = unchanged behaviour. ``False`` trades HBM for
    time: **−320.7 ms (−15.56%) for +0.809 GB per rank, losses bit-identical at
    the exact IEEE-754 level**, measured at 8L / tp2 × sp1 × fsdp2 / T=2576.
    See ``configs.ParallelConfig.reshard_after_forward``.

    Returns a dict of what was applied.
    """
    tp, sp, dp = _axis(mesh, "tp"), _axis(mesh, "sp"), _axis(mesh, "dp")
    out = {"tp": tp, "sp": sp, "dp": dp}
    if tp > 1:
        from omni_reason.parallel.tp import parallelize_videodit  # noqa: PLC0415
        out["tp_blocks"] = parallelize_videodit(model, mesh["tp"])
    if sp > 1:
        from omni_reason.parallel.sp import install_sp_self_attention  # noqa: PLC0415
        out["sp_blocks"] = install_sp_self_attention(model, mesh)
    if dp > 1:
        out["fsdp_blocks"] = apply_fsdp2(
            model, mesh["dp"], mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward,
            reshard_after_forward_blocks=reshard_after_forward_blocks,
            forward_prefetch=forward_prefetch, backward_prefetch=backward_prefetch)
        out["reshard_after_forward"] = reshard_after_forward
    return out


__all__ = [
    "init_dist", "destroy_dist", "is_dist_initialized", "world_size", "rank",
    "local_rank", "is_main_process", "validate_geometry", "build_mesh",
    "apply_fsdp2", "compile_blocks", "fsdp2_mp_policy", "apply_parallel",
]
