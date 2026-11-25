"""Explicit gradient MEAN for TP replicas, excluding every TP-sharded parameter.
No optimizer or checkpoint operations. Designed for the pinned dp16/tp4 layout.
"""
import torch
import torch.distributed as dist

class ReplicaGradientSync:
    def __init__(self, parameters, tp_group, tp_shard_ids, chunk_elements=16*1024*1024):
        assert tp_group is not None
        self.group = tp_group
        self.size = dist.get_world_size(tp_group)
        self.params = []
        for p in parameters:
            if id(p) in tp_shard_ids:
                continue
            if hasattr(p, 'device_mesh'):
                names = p.device_mesh.mesh_dim_names
                if names != ('dp',):
                    # The production root replicas are DP-sharded DTensors.
                    # TP-sharded block linears must never be averaged here.
                    assert names and 'tp' in names, str(names)
                    continue
            t = self.local(p)
            assert t.dtype == torch.float32, str(t.dtype)
            if t.numel():
                self.params.append(p)
        self.chunks=[]
        items=[]
        count=0
        for p in self.params:
            n=self.local(p).numel()
            if items and count+n>chunk_elements:
                self.chunks.append((items,count));items=[];count=0
            items.append(p);count+=n
        if items:self.chunks.append((items,count))
        self.device=self.local(self.params[0]).device if self.params else None
        self.buffer=torch.empty(max((n for _,n in self.chunks),default=0),device=self.device)

    @staticmethod
    def local(t):
        return t.to_local() if hasattr(t,'to_local') else t

    @torch.no_grad()
    def __call__(self):
        if not self.params:return
        active=torch.tensor([p.grad is not None for p in self.params],dtype=torch.int32,device=self.device)
        hi,lo=active.clone(),active.clone()
        dist.all_reduce(hi,op=dist.ReduceOp.MAX,group=self.group)
        dist.all_reduce(lo,op=dist.ReduceOp.MIN,group=self.group)
        assert bool(torch.equal(hi,lo)), 'TP grad-None mask mismatch; refusing inconsistent update'
        for ps,n in self.chunks:
            buf=self.buffer[:n]
            views=[];grads=[];offset=0
            for p in ps:
                shape=self.local(p).shape
                size=self.local(p).numel()
                view=buf[offset:offset+size].view(shape)
                offset+=size
                if p.grad is None:
                    view.zero_()
                else:
                    g=self.local(p.grad)
                    assert g.dtype==torch.float32
                    views.append(view);grads.append(g)
            if grads:torch._foreach_copy_(views,grads)
            dist.all_reduce(buf,op=dist.ReduceOp.SUM,group=self.group)
            buf.div_(self.size)
            if grads:torch._foreach_copy_(grads,views)

