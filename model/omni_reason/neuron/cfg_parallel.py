"""CFG placement only: preserve the original unconditioned context=None path."""
from contextlib import contextmanager
import importlib
import os
import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import all_gather_tensor

sample_module=importlib.import_module("omni_reason._vendor.reason.inference.sample")
OriginalDenoiser=sample_module.Denoiser

def make_gather(group, compile_device=True, fused=False):
    layout=os.environ.get('OMNI_CFG_GATHER_LAYOUT','paired')
    assert layout in ('paired','global','hostcc'),layout
    if layout=='global':
        ranks=dist.get_process_group_ranks(group);world=dist.get_world_size()
        assert len(ranks)==2 and ranks[1]-ranks[0]==world//2
    if layout=='hostcc':
        assert compile_device and os.environ.get('TORCH_NEURONX_ENABLE_HOST_CC')=='1'
        stream=torch.neuron.Stream()
        def host_gather(local):
            local=local.contiguous()
            output=torch.empty((local.shape[0]*2,*local.shape[1:]),device=local.device,dtype=local.dtype)
            compute=torch.neuron.current_stream();stream.wait_stream(compute)
            with torch.neuron.stream(stream):
                pending=dist.all_gather_into_tensor(output,local,group=group,async_op=True)
            pending.wait()
            compute.wait_stream(stream)
            return output
        if fused:
            def host_combine(local,scale):
                positive,negative=host_gather(local).chunk(2,dim=0)
                return negative+scale*(positive-negative)
            return host_combine
        return host_gather
    def gather(local):
        if layout=='global':
            values=all_gather_tensor(local,0,dist.group.WORLD).chunk(world,dim=0)
            return torch.cat((values[0],values[world//2]),dim=0)
        return all_gather_tensor(local,0,group)
    def combine(local,scale):
        positive,negative=gather(local).chunk(2,dim=0)
        return negative+scale*(positive-negative)
    fn=combine if fused else gather
    return torch.compile(fn,backend="neuron",fullgraph=True,dynamic=False) if compile_device else fn

@contextmanager
def parallel_cfg(mesh, *, compile_device=True, fused=False):
    assert mesh.size()==2,"Classifier-free guidance has exactly two branches"
    branch=mesh.get_local_rank()
    gather=make_gather(mesh.get_group(),compile_device,fused)
    class ParallelDenoiser(OriginalDenoiser):
        def __call__(self,x,sigma):
            if self.context is None or self.cfg_scale==1.0:
                return super().__call__(x,sigma)
            timesteps=(sigma*self.denoise_mask).to(x.dtype)
            velocity=self.model(
                x,timesteps,self.positions,mask=self.mask,
                context=self.context if branch==0 else None,
                context_mask=self.context_mask if branch==0 else None,
                bounds=self.bounds,**self.structural)
            if fused:
                return gather(velocity,self.cfg_scale)
            positive,negative=gather(velocity).chunk(2,dim=0)
            return negative+self.cfg_scale*(positive-negative)
    assert sample_module.Denoiser is OriginalDenoiser
    sample_module.Denoiser=ParallelDenoiser
    try:
        yield
    finally:
        sample_module.Denoiser=OriginalDenoiser

