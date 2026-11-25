"""Use direct packing only for >=512MiB FSDP buffers; retain fast small packing.

846MiB normal and650MiB CFG-dropout root buffers take the direct path.
This does not change gradients, topology, LR, data, optimizer or text cache.
"""
from . import direct_pack as base
MIN_BYTES = 512 * 1024**2
STATS = base.STATS
STATS.update(fallback_calls=0, threshold_bytes=MIN_BYTES)
_original = None

def selective_copy_in(unsharded_grads, reduce_scatter_input, world_size):
    if reduce_scatter_input.numel() * reduce_scatter_input.element_size() >= MIN_BYTES:
        return base.direct_copy_in(unsharded_grads, reduce_scatter_input, world_size)
    if _original is None:
        raise RuntimeError('selective repair is not installed')
    STATS['fallback_calls'] += 1
    return _original(unsharded_grads, reduce_scatter_input, world_size)

def install():
    global _original
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as fc
    if fc.foreach_reduce_scatter_copy_in is selective_copy_in:
        return
    if _original is not None:
        raise RuntimeError('another hook intervened')
    base.install()  # Includes signature/source-contract verification.
    _original = base._original
    fc.foreach_reduce_scatter_copy_in = selective_copy_in

def uninstall():
    global _original
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as fc
    if _original is None:
        return
    if fc.foreach_reduce_scatter_copy_in is not selective_copy_in:
        raise RuntimeError('another hook intervened')
    fc.foreach_reduce_scatter_copy_in = base.direct_copy_in
    base.uninstall()
    _original = None
