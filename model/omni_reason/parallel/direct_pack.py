"""Opt-in FSDP dim0 gradient packing without a full concatenation temporary.

No optimizer, model, package, or checkpoint writes. Install in an isolated process.
The destination has already been allocated by FSDP. Each copied source/destination
slice is contiguous; padding is zeroed only where necessary. No reduction changes.
"""
import inspect
import math
import torch

STATS = dict(calls=0, input_bytes=0, padding_bytes=0, max_slice_bytes=0)
_original = None


@torch.no_grad()
def direct_copy_in(unsharded_grads, reduce_scatter_input, world_size):
    gs = list(unsharded_grads)
    out = reduce_scatter_input
    if not isinstance(world_size, int) or world_size < 1 or not gs:
        raise ValueError("positive integer world_size and non-empty grads required")
    if out.dtype not in (torch.float32, torch.bfloat16) or not out.is_contiguous():
        raise ValueError("contiguous FP32/BF16 destination required")
    plans = []
    width = 0
    dtype = gs[0].dtype
    for g in gs:
        if g.ndim < 1 or not g.numel() or not g.is_contiguous():
            raise ValueError("non-empty contiguous gradients required")
        if g.dtype != dtype or dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("uniform FP32/BF16 gradients required")
        if g.device != out.device or torch._C._overlaps(g, out):
            raise ValueError("same device and non-overlapping source/output required")
        rows = (g.shape[0] + world_size - 1) // world_size
        tail = math.prod(g.shape[1:])
        n = rows * tail
        plans.append((g, rows, tail, width, n))
        width += n
    if out.numel() != world_size * width:
        raise ValueError("destination size does not match dim0 padded packing")
    # All contract checks above occur before modifying the destination.
    matrix = out.view(world_size, width)
    destinations, sources = [], []
    for g, rows, tail, offset, n in plans:
        for rank in range(world_size):
            start = rank * rows
            count = max(0, min(rows, g.shape[0] - start))
            used = count * tail
            dst = matrix[rank].narrow(0, offset, n)
            if used:
                src = g.narrow(0, start, count).view(-1)
                destinations.append(dst.narrow(0, 0, used))
                sources.append(src)
                STATS['max_slice_bytes'] = max(STATS['max_slice_bytes'], used * out.element_size())
            if used < n:
                dst.narrow(0, used, n - used).zero_()
                STATS['padding_bytes'] += (n - used) * out.element_size()
    if sources:
        torch._foreach_copy_(destinations, sources)
    STATS['calls'] += 1
    STATS['input_bytes'] += sum(g.numel() * g.element_size() for g in gs)


def install():
    global _original
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as fc
    if fc.foreach_reduce_scatter_copy_in is direct_copy_in:
        return
    if _original is not None:
        raise RuntimeError("another hook replaced this repair; refusing to overwrite")
    fn = fc.foreach_reduce_scatter_copy_in
    if tuple(inspect.signature(fn).parameters) != ('unsharded_grads', 'reduce_scatter_input', 'world_size'):
        raise RuntimeError("unverified FSDP copy-in signature")
    if 'torch.ops.fsdp.chunk_cat' not in inspect.getsource(fn):
        raise RuntimeError("unverified FSDP copy-in implementation")
    _original = fn
    fc.foreach_reduce_scatter_copy_in = direct_copy_in


def uninstall():
    global _original
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as fc
    if _original is not None:
        if fc.foreach_reduce_scatter_copy_in is not direct_copy_in:
            raise RuntimeError("another hook intervened; refusing to overwrite")
        fc.foreach_reduce_scatter_copy_in = _original
        _original = None
