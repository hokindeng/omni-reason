"""Bit-exact removal of two `torch.cat` calls inside `torch_neuronx`'s collective
and mixed-precision copy paths — **measured −132.2 ms (−7.6%) per training step
for +0.000 GB, losses and grad-norms bit-identical**.

WHAT THIS IS, IN ONE PARAGRAPH
==============================
Two functions shipped inside `torch_neuronx` assemble a large contiguous buffer
with `torch.cat`. On the Neuron eager backend each `torch.cat` is a separate op
launch, and these two run 45 times apiece per step over ~15.6 GB. Replacing the
`torch.cat` with `torch.empty` + `Tensor.copy_` into `narrow` views moves the
identical bytes to the identical destination — a copy is a copy, so the result is
**bitwise identical** — but does it without the `cat` op boundary. That is worth
132.2 ms of a 1,745.3 ms step at 8L, measured as a direct A/B on a gated harness.

This is a **monkey-patch of vendor internals**, applied opt-in, and it is written
to fail loudly rather than silently no-op if the shipped `torch_neuronx` changes.
Read `WHY A MONKEY-PATCH` and `WHEN TO DELETE THIS FILE` below before touching it.

THE TWO SITES (measured, not guessed)
=====================================
Found by recording the calling `file:line` of every `torch.cat` in a real step
(a one-off profiling census, not part of this repo). Per-step totals:

    M1  18 x 9,663.7 MB  torch_neuronx/distributed/utils.py
        18 x   715.7 MB    `_create_input_bucket_generator`
    M2  16 x 4,302.0 MB  torch_neuronx/python_ops/foreach_copy.py
         2 x   887.6 MB    `_fused_cross_dtype_copy`

    (for scale, the model's OWN cat sites -- `rope.py` + `timestep.py` -- are
     95 MB, i.e. 0.6% of the traffic. They are NOT worth touching.)

**M1** is the bucketed reduce-scatter. When a collective's input exceeds
`COLLECTIVE_BUCKETSIZE_IN_MB` (default 512), the input is processed in buckets,
and each bucket is built by `torch.cat`-ing one strided slice per rank.
**M2** is FSDP2's fp32-master -> bf16-working-copy cast. When the destinations are
one contiguous range but the sources are scattered, it `torch.cat`s all ~30
scattered fp32 sources into one buffer and then does a single device cast.

⚠ **THE BUCKETING ITSELF IS LOAD-BEARING — DO NOT "FIX" IT BY TURNING IT OFF.**
Every environment knob that disables the bucketing was measured and every one is a
large REGRESSION: `COLLECTIVE_BUCKETSIZE_IN_MB=8192` **+397.6 ms**,
`NEURON_USE_SPLIT_REDUCE_SCATTER=0` **+385.9 ms**, both flags off **+397.9 ms**,
and the falsification control `COLLECTIVE_BUCKETSIZE_IN_MB=64` (more buckets)
**+482.8 ms**. The chunking strategy is worth ~400 ms; only its `cat` is waste.
This patch keeps the strategy and changes only the assembly primitive.

MEASURED (8L / 2.372B / 4 ranks / tp2 x sp1 x fsdp2 / T=2576 / Neuron SDK 2.31)
===============================================================================
Gated harness, NEFF cache saturated, zero compiler activity in the timed window,
FOUR interleaved baselines (spread 11.2 ms = 0.64%), 21 ms noise floor:

    | variant                      | step       | delta      | peak mem  |
    |------------------------------|------------|------------|-----------|
    | baseline (reshard=False)     | 1,745.3 ms | --         | 14.407 GB |
    | M1 only                      | 1,673.5 ms | **-71.8**  | 14.407 GB |
    | M2 only                      | 1,687.3 ms | **-58.0**  | 14.407 GB |
    | **both (this module)**       | 1,613.2 ms | **-132.2** | 14.407 GB |

M1 + M2 = -129.8 vs -132.2 measured together: the two effects are independent and
additive to within 2.4 ms. **Peak memory is unchanged to three decimals on all 4
ranks, so this is a free win** -- it does not compete with the memory budget the
way `reshard_after_forward=False` does (that one costs +0.809 GB for -320.7 ms =
396 ms/GB). ms/GB is **N/A** here: the denominator is zero, and quoting a ratio
would be inventing a number.

Losses AND grad-norms are **bit-identical** (`float.hex()`, 8/8 steps) to the
baseline. That is the expected result, not a lucky one: both replacements are pure
copies. No arithmetic, no reduction, no cast, so there is no reordering that could
change a bit. M2's cast -- the only rounding site -- is untouched; only the
assembly of its input changes.

⚠ SCALE-LIMITED. 8 layers / 4 ranks / synthetic latents. The full-scale model is
48 layers / 64 ranks. The `cat` count scales with the number of FSDP2 units and
collective buckets, so the mechanism applies at 48L, but **do not extrapolate the
132.2 ms.**

WHY A MONKEY-PATCH
==================
Both functions are private (`_`-prefixed) implementation details of an AWS-shipped
package inside the PyTorch Native container. There is no hook, no subclass point,
and no environment variable that changes the assembly primitive (the env vars only
turn the whole bucketing strategy off, which costs ~400 ms). The alternatives are
to vendor a fork of `torch_neuronx` or to patch at runtime; patching is far less
invasive and is trivially reversible.

The right long-term fix is in `torch_neuronx` itself. **This module is a bridge
until that lands**, which is why it is opt-in and version-guarded.

WHEN TO DELETE THIS FILE
========================
Delete it the moment either is true:
  * a `torch_neuronx` release replaces these `torch.cat` calls itself (check with
    `python -c "import inspect, torch_neuronx.distributed.utils as u;
    print(inspect.getsource(u._create_input_bucket_generator))"`), or
  * the patch stops applying cleanly -- in which case `apply_cat_copy_patches`
    RAISES by default rather than silently doing nothing.

The self-check below is the mechanism that tells you. It is deliberately strict.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger("omni_reason.parallel.neuron_cat_patch")

__all__ = ["apply_cat_copy_patches", "cat_via_copy", "describe"]

# module-level so callers can assert the patch was exercised, not merely
# installed. A patch that applied but was never entered saves nothing and is
# indistinguishable from a no-op without this.
CALLS: dict[str, int] = {}

# Set once both patches are installed. LOAD-BEARING, not bookkeeping: `_self_check`
# asserts the vendor target still calls `torch.cat`, and OUR REPLACEMENT DOES NOT.
# So a second `apply_cat_copy_patches(strict=True)` would inspect our own
# replacement, conclude the SDK had been fixed, and RAISE.
_APPLIED = False


def cat_via_copy(parts, dim: int = 0) -> torch.Tensor:
    """Bit-exact `torch.cat(parts, dim)` via preallocate + `copy_` into `narrow`.

    Identical output values, dtype, device and shape. There is no arithmetic here,
    so "bit-exact" is a structural property rather than a numerical hope: every
    output element is a copy of exactly one input element.

    The output dtype/device come from `parts[0]`, matching `torch.cat`. ⚠ Do NOT
    hard-code a dtype: M2's sources are the **fp32 master weights** and its
    destination is the bf16 working copy, so assembling into a bf16 buffer would
    round the masters before the intended single cast -- a silent precision loss.
    """
    parts = list(parts)
    d = dim % parts[0].dim()
    shape = list(parts[0].shape)
    shape[d] = sum(int(p.shape[d]) for p in parts)
    out = torch.empty(shape, dtype=parts[0].dtype, device=parts[0].device)
    off = 0
    for p in parts:
        n = int(p.shape[d])
        out.narrow(d, off, n).copy_(p)
        off += n
    return out


def _patch_bucket_generator() -> str:
    """M1: `torch_neuronx.distributed.utils._create_input_bucket_generator`.

    Preserves the generator protocol exactly: same number of buckets, same order,
    same contents, including the `remainder` bucket and the `num_chunks == 0`
    passthrough. Only the per-bucket assembly changes.

    PATCH POINT. `_create_input_bucket_generator` is not re-exported into
    `backend.py`'s `from .utils import (...)` list; its only caller is
    `get_reduce_scatter_inputs_outputs`, in the same module, as a module-global
    lookup. So rebinding the module attribute is both sufficient and necessary --
    verified by reading the import list and the call site.
    """
    import torch_neuronx.distributed.utils as U

    def gen(input_flat, world_size, num_elements_per_block,
            num_elem_to_pick_per_block, num_chunks, remainder):
        if num_chunks > 0:
            for chunk_idx in range(num_chunks):
                base = chunk_idx * num_elem_to_pick_per_block
                CALLS["m1_chunk"] = CALLS.get("m1_chunk", 0) + 1
                yield cat_via_copy([
                    input_flat[rank * num_elements_per_block + base:
                               rank * num_elements_per_block + base
                               + num_elem_to_pick_per_block]
                    for rank in range(world_size)], 0)
            if remainder > 0:
                base = num_chunks * num_elem_to_pick_per_block
                CALLS["m1_remainder"] = CALLS.get("m1_remainder", 0) + 1
                yield cat_via_copy([
                    input_flat[rank * num_elements_per_block + base:
                               rank * num_elements_per_block + base + remainder]
                    for rank in range(world_size)], 0)
        else:
            CALLS["m1_passthrough"] = CALLS.get("m1_passthrough", 0) + 1
            yield input_flat

    U._create_input_bucket_generator = gen
    if U._create_input_bucket_generator is not gen:      # pragma: no cover
        raise RuntimeError("M1 rebind did not take")
    return "M1 distributed/utils._create_input_bucket_generator"


def _patch_foreach_copy() -> str:
    """M2: `torch_neuronx.python_ops.foreach_copy.ForeachCopyNeuronImpl.
    _fused_cross_dtype_copy`.

    Preserves semantics exactly: the same `src_flat` contents are handed to the
    same `device_cast_neuron_to_neuron` call with the same destination view. The
    CAST -- the only place rounding happens -- is untouched.

    PATCH POINT. It is invoked as `self._fused_cross_dtype_copy(...)`, so the
    class attribute is the binding the caller resolves; `neuron_op` registered the
    class rather than a bound method, so rebinding on the class reaches the live
    dispatch instance.
    """
    from torch_neuronx.python_ops.base import ExecutionResult
    from torch_neuronx.python_ops.foreach_copy import ForeachCopyNeuronImpl

    def fused(self, dst_list, src_list):
        from torch_neuronx.python_ops.device_cast import (
            device_cast_neuron_to_neuron,
        )
        CALLS["m2_fused"] = CALLS.get("m2_fused", 0) + 1
        total = sum(t.numel() for t in dst_list)
        dst_flat = torch.as_strided(
            dst_list[0], (total,), (1,),
            storage_offset=dst_list[0].storage_offset())
        src_flat = cat_via_copy([s for s in src_list if s.numel() > 0], 0)
        device_cast_neuron_to_neuron(src_flat, dst_flat)
        return ExecutionResult(success=True, output=None)

    ForeachCopyNeuronImpl._fused_cross_dtype_copy = fused
    if ForeachCopyNeuronImpl._fused_cross_dtype_copy is not fused:  # pragma: no cover
        raise RuntimeError("M2 rebind did not take")
    return "M2 python_ops/foreach_copy._fused_cross_dtype_copy"


def _target_calls_cat(fn, label: str) -> list[str]:
    """Does `fn` still contain a `torch.cat` call? Returns complaints.

    ⚠ THIS MUST FAIL CLOSED. The first version did `try: src = inspect.getsource(fn)
    except OSError: src = ""` and then `if src and "torch.cat" not in src`, so an
    unreadable source SKIPPED the check and `_self_check` reported HEALTHY. That is
    fail-OPEN on the one guard whose entire job is to notice that the patch no
    longer applies. A mutation test caught it: a dynamically-defined cat-free stub
    has no retrievable source, so the guard silently passed it.

    Falls back to the code object's constants and names, which are available even
    when the source file is not (e.g. a function defined in an exec'd string, or a
    vendor shipped without .py files). If BOTH inspection routes fail, that is
    itself a complaint -- never a pass.
    """
    import inspect
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        src = None
    if src is not None:
        return [] if "torch.cat" in src else [
            f"{label} no longer calls `torch.cat` -- the SDK may already have "
            f"fixed this; DELETE this module rather than patching"]

    code = getattr(fn, "__code__", None)
    if code is None:
        return [f"{label}: cannot inspect (no source and no code object), so the "
                f"patch CANNOT be verified -- refusing to report healthy"]
    if "cat" in code.co_names:
        return []
    return [f"{label} no longer references `cat` (source unavailable; checked the "
            f"code object's names) -- refusing to report healthy"]


def _self_check() -> list[str]:
    """Verify the vendor code still looks like what we measured.

    Returns a list of complaints (empty == healthy). This exists because the
    dangerous failure mode for a vendor monkey-patch is not a crash -- it is a
    SILENT NO-OP after an SDK upgrade, which would quietly return the 132.2 ms and
    leave a confusing patch in the tree that everyone assumes is working.

    ⚠ ONLY MEANINGFUL BEFORE THE PATCH IS APPLIED. Once applied, the targets ARE
    our replacements, which deliberately contain no concatenation call, so this
    reports "the SDK may already have fixed this" -- a true statement about the
    installed function and a misleading one about the SDK. `apply_cat_copy_patches`
    therefore consults it only when `_APPLIED` is False. Callers wanting a
    post-application health signal should read `_APPLIED` and `CALLS` instead; see
    `describe()`.
    """
    bad: list[str] = []
    try:
        import torch_neuronx.distributed.utils as U
    except Exception as e:
        return [f"torch_neuronx.distributed.utils not importable: {e!r}"]

    fn = getattr(U, "_create_input_bucket_generator", None)
    if fn is None:
        bad.append("M1 target `_create_input_bucket_generator` no longer exists")
    else:
        bad += _target_calls_cat(fn, "M1 target")

    caller = getattr(U, "get_reduce_scatter_inputs_outputs", None)
    if caller is not None:
        import inspect
        try:
            csrc = inspect.getsource(caller)
        except (OSError, TypeError):
            csrc = None
        if csrc is not None and "_create_input_bucket_generator(" not in csrc:
            bad.append("M1's expected caller no longer calls it by that name")

    try:
        from torch_neuronx.python_ops.foreach_copy import ForeachCopyNeuronImpl
    except Exception as e:
        bad.append(f"M2 module not importable: {e!r}")
    else:
        m2 = getattr(ForeachCopyNeuronImpl, "_fused_cross_dtype_copy", None)
        if m2 is None:
            bad.append("M2 target `_fused_cross_dtype_copy` no longer exists")
        else:
            bad += _target_calls_cat(m2, "M2 target")
    return bad


def apply_cat_copy_patches(*, strict: bool = True) -> int:
    """Install both patches. Returns the number applied (0, 1 or 2).

    ``strict=True`` (default) RAISES if the shipped `torch_neuronx` no longer
    matches what was measured. That is deliberate: a monkey-patch of vendor
    internals that silently stops applying is worse than one that fails loudly,
    because the performance quietly regresses and the code still looks live. Pass
    ``strict=False`` to degrade to a warning (e.g. on a non-Neuron host, or to keep
    a CI job green across an SDK bump).

    **Idempotent.** A second call is a no-op returning 2. This is not cosmetic:
    `_self_check` looks for `torch.cat` in the target, and our replacement does not
    contain one, so without the `_APPLIED` short-circuit a second strict call would
    inspect our OWN function, conclude "the SDK already fixed this", and raise.
    """
    global _APPLIED
    if _APPLIED:
        logger.debug("neuron_cat_patch: already applied, no-op")
        return 2

    complaints = _self_check()
    if complaints:
        msg = ("neuron_cat_patch: the shipped torch_neuronx no longer matches "
               "what this patch was measured against:\n  - "
               + "\n  - ".join(complaints)
               + "\nSee parallel/neuron_cat_patch.py 'WHEN TO DELETE THIS FILE'.")
        if strict:
            raise RuntimeError(msg)
        logger.warning(msg)
        return 0

    applied = [_patch_bucket_generator(), _patch_foreach_copy()]
    _APPLIED = True
    logger.info("neuron_cat_patch: applied %d bit-exact cat->copy patches (%s)",
                len(applied), "; ".join(applied))
    return len(applied)


def describe() -> dict:
    """A health snapshot safe to log AFTER application.

    Prefer this over `_self_check()` once the patch is on: post-application the
    self-check inspects our own replacements and reports drift, which is true of the
    installed function but reads as "the SDK changed" and has confused a log reader
    already. `applied` plus a non-zero `calls` is the signal that matters -- an
    applied patch with all-zero counters is doing nothing.
    """
    return {
        "applied": _APPLIED,
        "calls": dict(CALLS),
        "exercised": sum(CALLS.values()) > 0,
        # only meaningful pre-application; None once applied, to avoid inviting a
        # misreading
        "vendor_matches": (not _self_check()) if not _APPLIED else None,
    }
