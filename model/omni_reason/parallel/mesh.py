"""Process-group lifecycle + device-mesh construction.

Native torch.distributed on ``device="neuron"`` (gloo backend — the Neuron
runtime routes collectives; there is no nccl). Builds the named ``DeviceMesh``
the other parallel modules slice: ``mesh["tp"]`` (tensor parallel, tp.py),
``mesh["sp"]`` (sequence parallel, sp.py), ``mesh["dp"]`` (FSDP2, fsdp.py).
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("omni_reason.parallel.mesh")


# --------------------------------------------------------------- process group
def is_torchrun_launch() -> bool:
    """True if launched under torchrun (RANK/WORLD_SIZE/LOCAL_RANK present)."""
    return all(k in os.environ for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK"))


# Process-group collective timeout. gloo's stock default is 30 MINUTES, which is
# shorter than a single 48L first-touch NEFF compile (~15-45 min per rank, and
# ranks do not share the compile cache — rank-specific HLO constants). The first
# rank to finish then blocks on a collective waiting for the slowest and the whole
# run dies on a timeout that is really just compile skew. Default generously and
# make it tunable: OMNI_REASON_PG_TIMEOUT_S (seconds).
PG_TIMEOUT_S = float(os.environ.get("OMNI_REASON_PG_TIMEOUT_S", 4 * 3600))


def init_dist(backend: str | None = None) -> bool:
    """Initialize the default process group from torchrun env vars.

    Backend defaults to **gloo** (Neuron has no nccl; the NRT handles device
    collectives under gloo's control plane — matches the Trainium native route).
    No-op (returns False) when not launched under torchrun. Idempotent.

    The collective timeout is `OMNI_REASON_PG_TIMEOUT_S` (default 4 h) rather
    than gloo's 30 min —
    see the note on `PG_TIMEOUT_S`.
    """
    import datetime  # noqa: PLC0415

    import torch.distributed as dist  # noqa: PLC0415

    if dist.is_available() and dist.is_initialized():
        return True
    if not is_torchrun_launch():
        return False
    dist.init_process_group(
        backend=backend or "gloo",
        timeout=datetime.timedelta(seconds=PG_TIMEOUT_S),
    )
    # the timeout above applies to the WORLD group only. Every FSDP2 / TP collective runs on
    # the DeviceMesh SUB-groups, which `init_device_mesh` creates with `new_group(timeout=None)` ->
    # `_get_default_timeout(backend)` -> the module-level `default_pg_timeout` (30 min) for a non-NCCL backend.
    # A first-touch compile skew or one stuck rank would hit that 30 min, not our 4-6 h. Raise the module default
    # so the sub-groups inherit the same timeout (torch 2.11 reads the global at new_group time).
    import torch.distributed.distributed_c10d as _c10d  # noqa: PLC0415
    _c10d.default_pg_timeout = datetime.timedelta(seconds=PG_TIMEOUT_S)
    logger.info(
        "init_dist: backend=%s world=%s rank=%s local_rank=%s pg_timeout=%.0fs",
        backend or "gloo", os.environ["WORLD_SIZE"], os.environ["RANK"],
        os.environ["LOCAL_RANK"], PG_TIMEOUT_S,
    )
    return True


def is_dist_initialized() -> bool:
    import torch.distributed as dist  # noqa: PLC0415
    return dist.is_available() and dist.is_initialized()


def destroy_dist() -> None:
    import torch.distributed as dist  # noqa: PLC0415
    if is_dist_initialized():
        dist.destroy_process_group()


def world_size() -> int:
    import torch.distributed as dist  # noqa: PLC0415
    return dist.get_world_size() if is_dist_initialized() else 1


def rank() -> int:
    import torch.distributed as dist  # noqa: PLC0415
    return dist.get_rank() if is_dist_initialized() else 0


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    return rank() == 0


# ------------------------------------------------------------------- mesh build
def validate_geometry(tp: int, sp: int, dp: int, *, heads: int | None = None,
                      seq_lens=(), attention_backend: str | None = None) -> None:
    """Refuse an impossible TP × SP × FSDP geometry BEFORE anything is built.

    Always: every degree is an ``int >= 1`` (a yaml ``tp: "4"`` stays a str and
    would only fail deep inside torch) and, under torchrun, ``world == tp*sp*dp``.
    With the optional model/data facts: ``heads % tp == 0`` (each rank keeps
    ``heads // tp`` heads), every packed length in ``seq_lens`` is a multiple of
    ``sp`` (``parallel.sp.shard_sequence``), and ``nki_flash`` is refused with
    ``sp > 1`` (the kernel path reshapes K/V with the local Q length — see
    ``parallel.sp.install_sp_self_attention``). ``build_mesh`` runs the
    degree/world part; ``cli.py`` can pass the rest from the config.
    """
    import torch.distributed as dist  # noqa: PLC0415

    for name, v in (("tp", tp), ("sp", sp), ("fsdp", dp)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"parallel.{name} must be an int >= 1, got {v!r} "
                             f"({type(v).__name__})")
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        if world != tp * sp * dp:
            raise ValueError(f"world_size {world} != tp*sp*fsdp = {tp}*{sp}*{dp} = "
                             f"{tp * sp * dp}; set --nproc_per_node={tp * sp * dp} "
                             "or fix parallel.{tp,sp,fsdp}")
    if heads is not None and heads % tp:
        raise ValueError(f"model.heads={heads} is not divisible by parallel.tp={tp}; "
                         "each TP rank must hold a whole number of heads")
    for t in seq_lens:
        if t and t % sp:
            raise ValueError(f"packed length {t} is not divisible by parallel.sp={sp} "
                             "(data.pad_to / pad_to_buckets must be multiples of sp)")
    if sp > 1 and attention_backend == "nki_flash":
        raise ValueError(
            "model.attention_backend='nki_flash' is not supported with parallel.sp > 1: "
            "after the SP all-gather K/V hold sp*T_local rows and the nki paths "
            "reshape them with the local Q length. Use sdpa with sp > 1.")


def build_mesh(dp: int, sp: int, tp: int, device_type: str = "neuron",
               mesh_order: str = "dp_outer"):
    """3D ``(dp, sp, tp)`` mesh for TP × SP × FSDP2 — or 2D ``(dp, tp)`` when
    ``sp == 1``. world MUST equal ``dp * sp * tp`` (``validate_geometry``).
    ``mesh["dp"]`` feeds FSDP2 ``fully_shard``; ``mesh["tp"]`` the TP plan;
    ``mesh["sp"]`` seq collectives. SP sub-mesh handles are cached on the mesh
    (see ``_cache_sp_handles``). Inference builds the same mesh with ``dp=1``."""
    from torch.distributed.device_mesh import init_device_mesh  # noqa: PLC0415

    validate_geometry(tp, sp, dp)
    if sp > 1:
        mesh = init_device_mesh(device_type, (dp, sp, tp),
                                mesh_dim_names=("dp", "sp", "tp"))
        _cache_sp_handles(mesh)
    elif mesh_order == "tp_outer":
        # TP on the OUTER axis -> a TP group is {r, r + dp} (different
        # chips) and the FSDP group is dp CONTIGUOUS ranks (whole chips). Needed at
        # tp2 on trn2: the default (dp, tp) layout gives FSDP the stride-2 group
        # [0,2,4,...,62] (two logical cores per chip) for which the Neuron
        # collectives runtime has no algorithm ("no_hier no_mesh") -> SIGSEGV
        # in the first collective, compiled and eager alike. FSDP2 rebuilds its
        # own (dp, tp) SPMD mesh from the named sub-meshes, so dim order here is
        # free; every consumer indexes mesh["dp"] / mesh["tp"] by name.
        mesh = init_device_mesh(device_type, (tp, dp), mesh_dim_names=("tp", "dp"))
    else:
        mesh = init_device_mesh(device_type, (dp, tp), mesh_dim_names=("dp", "tp"))
    return mesh


def _cache_sp_handles(mesh) -> None:
    """Stash SP sub-mesh size/group/local-rank as plain values on ``mesh`` so the
    compiled forward never re-indexes ``mesh["sp"]`` (on torch 2.11 that builds a
    sub-mesh → ``DeviceMesh.__repr__`` → reads the removed private
    ``_mesh_dim_names`` → Dynamo escalates to a fatal InternalTorchDynamoError).
    These are run-constants."""
    sp_sub = mesh["sp"]
    mesh._sp_size = sp_sub.size()
    mesh._sp_group = sp_sub.get_group()
    mesh._sp_local_rank = sp_sub.get_local_rank()


__all__ = [
    "is_torchrun_launch", "init_dist", "is_dist_initialized", "destroy_dist",
    "world_size", "rank", "local_rank", "is_main_process",
    "validate_geometry", "build_mesh",
]
