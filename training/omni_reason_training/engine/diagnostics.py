"""Exact logical-parameter geometry and RNG-isolated, read-only probes."""
from contextlib import contextmanager
import hashlib
import math
import torch
from torch.distributed.tensor import Shard
from torch.distributed.tensor.placement_types import _StridedShard
from .checkpoint import rng_state, restore_rng


def local(value):
    return value.to_local() if hasattr(value,'to_local') else value


def contribution(parameter, world_size, manual_tp_ids=(), tp_size=1):
    shards = 1
    if hasattr(parameter,'placements'):
        for axis,placement in enumerate(parameter.placements):
            # The pinned runtime's is_shard() excludes _StridedShard.
            if isinstance(placement,(Shard,_StridedShard)):
                shards *= parameter.device_mesh.size(axis)
    if id(parameter) in manual_tp_ids:
        shards *= tp_size
    return shards/world_size


@contextmanager
def isolated_rng(generator, seed):
    import random
    import numpy as np
    state = rng_state(generator)
    try:
        random.seed(seed); np.random.seed(seed % 2**32)
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        if generator is not None:
            generator.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        yield
    finally:
        restore_rng(state,generator)


class Geometry:
    def __init__(self, model, world_size=1, manual_tp_ids=(), tp_size=1,
                 rank=0, dimensions=4096, seed=4713):
        self.params = list(model.parameters())
        self.sizes = [local(p).numel() for p in self.params]
        self.weights = [contribution(p,world_size,manual_tp_ids,tp_size) for p in self.params]
        self.layout=[dict(name=n,size=s,weight=w,placements=str(getattr(p,'placements',None)),
                         mesh_shape=list(p.device_mesh.shape) if hasattr(p,'device_mesh') else None)
                     for (n,p),s,w in zip(model.named_parameters(),self.sizes,self.weights)]
        self.total = sum(self.sizes)
        generator = torch.Generator().manual_seed(seed+rank)
        self.coordinates = torch.randint(self.total,(dimensions,),generator=generator)
        self.indices = []; offset = 0
        for p,size in zip(self.params,self.sizes):
            slots = torch.where((self.coordinates >= offset)&(self.coordinates < offset+size))[0]
            self.indices.append((slots,(self.coordinates[slots]-offset).to(local(p).device)))
            offset += size
        self.signature = hashlib.sha256(self.coordinates.numpy().tobytes()).hexdigest()

    def project(self):
        result = torch.zeros(len(self.coordinates)); pieces=[]; positions=[]
        for p,weight,(slots,indices) in zip(self.params,self.weights,self.indices):
            if len(slots) and p.grad is not None:
                pieces.append(local(p.grad).detach().reshape(-1)[indices].float()*
                              math.sqrt(weight*self.total/len(result)))
                positions.append(slots)
        if pieces:
            result[torch.cat(positions)] = torch.cat(pieces).cpu()
        return result

    def capture(self, gradients=False):
        result = torch.empty(self.total,dtype=torch.float32); offset=0
        for p,size in zip(self.params,self.sizes):
            value = p.grad if gradients else p
            if value is None:
                result[offset:offset+size].zero_()
            else:
                result[offset:offset+size].copy_(local(value).detach().reshape(-1))
            offset += size
        return result

    def dot(self,left,right):
        result=0.; offset=0
        for size,weight in zip(self.sizes,self.weights):
            for start in range(offset,offset+size,1048576):
                end=min(start+1048576,offset+size)
                result += weight*float(torch.dot(left[start:end].double(),right[start:end].double()))
            offset+=size
        return result


def probe_groups(geometry,generator,groups,batches,backward,synchronize,seed):
    original_grads=[p.grad for p in geometry.params]; vectors={}
    try:
        # Reset the same RNG seed per group: group order does not change its noise.
        for name,indices in groups.items():
            with isolated_rng(generator,seed[name] if isinstance(seed,dict) else seed):
                for p in geometry.params:
                    p.grad=None
                for batch in batches(name):
                    backward(batch,1/len(indices))
                synchronize()
                vectors[name]=geometry.capture(gradients=True)
                if not torch.isfinite(vectors[name]).all():
                    raise RuntimeError('Nonfinite probe gradient: '+name)
    finally:
        for p,gradient in zip(geometry.params,original_grads):
            p.grad=gradient
    return vectors


def group_metrics(geometry,vectors,delta,reduce_sum):
    names=list(vectors); values=list(vectors.values())
    if delta is not None:
        names.append('actual_adam_delta'); values.append(delta)
    gram=torch.zeros((len(values),len(values)),dtype=torch.float64)
    for i,a in enumerate(values):
        for j in range(i,len(values)):
            gram[i,j]=gram[j,i]=geometry.dot(a,values[j])
    gram=reduce_sum(gram)
    norms=gram.diag().clamp_min(0).sqrt()
    cosine=gram/(norms[:,None]*norms[None,:]).clamp_min(1e-30)
    return dict(names=names,dot=gram.tolist(),cosine=cosine.tolist(),norms=norms.tolist(),
        exact_full_gradient=True,delta_sign='theta_after - theta_before; negative dot predicts loss decrease')


def projection_metrics(current,previous,reduce_sum):
    values=reduce_sum(torch.tensor([float(current.dot(current)),
        0. if previous is None else float(previous.dot(previous)),
        0. if previous is None else float(current.dot(previous))],dtype=torch.float64))
    denom=float((values[0]*values[1]).clamp_min(0).sqrt())
    return None if previous is None or denom==0 else float(values[2])/denom

