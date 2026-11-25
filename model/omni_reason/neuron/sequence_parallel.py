"""Inference-only CP with compiled functional gathers and exact packed visibility."""
from contextlib import contextmanager
import torch
from torch.distributed._functional_collectives import all_gather_tensor
from omni_reason.neuron.compute import RequestCompute
from omni_reason._vendor.reason.model.transformer.rope import apply_rope
from omni_reason._vendor.reason.model.transformer.transformer import _apply_head_gate

def shard(x,mesh,dim):
    size=mesh.size();rank=mesh.get_local_rank()
    assert x.shape[dim]%size==0
    length=x.shape[dim]//size
    return x.narrow(dim,rank*length,length).contiguous()

@contextmanager
def parallel_attention(model,mesh):
    assert mesh.size()>1
    group=mesh.get_group();original=[]
    def make(attn):
        def forward(x,pe=None,mask=None,bounds=None):
            q=attn.q_norm(attn.to_q(x));k=attn.k_norm(attn.to_k(x));v=attn.to_v(x)
            if pe is not None:
                q=apply_rope(q,*pe,attn.heads);k=apply_rope(k,*pe,attn.heads)
            # Key and value rows carry their original positions before exchange.
            kv=all_gather_tensor(torch.cat((k,v),dim=-1).contiguous(),1,group)
            k,v=kv.chunk(2,dim=-1)
            b,tq,_=q.shape;tk=k.shape[1]
            q=q.view(b,tq,attn.heads,-1).transpose(1,2)
            k=k.view(b,tk,attn.heads,-1).transpose(1,2)
            v=v.view(b,tk,attn.heads,-1).transpose(1,2)
            o=attn.attend(q,k,v,mask=mask,bounds=bounds)
            o=o.transpose(1,2).reshape(b,tq,-1)
            return attn.to_out(_apply_head_gate(o,x,attn.to_gate_logits,attn.heads))
        return forward
    for block in model.blocks:
        original.append((block.attn,block.attn.forward));block.attn.forward=make(block.attn)
    try:yield
    finally:
        for module,forward in original:module.forward=forward

class SequenceCompute(RequestCompute):
    def __init__(self,model,batch,mesh,**kwargs):
        super().__init__(model,batch,**kwargs)
        self.mesh=mesh
        self.local_pe=tuple(shard(p,mesh,2) for p in self.pe)
        def gather(x):return all_gather_tensor(x,1,mesh.get_group())
        self.gather=torch.compile(gather,backend='neuron',fullgraph=True,dynamic=False) if model.patchify_proj.weight.device.type=='neuron' else gather

    def __call__(self,tokens,timesteps,positions,mask=None,context=None,context_mask=None,bounds=None,**structural):
        if tokens is not self.last_tokens or timesteps is not self.last_timesteps:
            x,ada,emb=self._prepare_step(tokens,timesteps)
            self.shared=(shard(x,self.mesh,1),shard(ada,self.mesh,2 if self.model.ada_layout=='split' else 1),shard(emb,self.mesh,1))
            self.last_tokens,self.last_timesteps=tokens,timesteps
        x,ada,t_emb=self.shared
        if mask is not None and mask.shape[-2]!=1:mask=shard(mask,self.mesh,mask.ndim-2)
        if bounds is not None:bounds=tuple(shard(p,self.mesh,1) for p in bounds)
        ctx=ctx_bias=prompt_ada=None
        if context is not None:
            if context is not self.original_context:raise ValueError('Context changed')
            ctx,ctx_bias=self.context,self.context_bias
            # Use full timesteps: a condition-only CP rank still needs target sigma.
            prompt_ada,_=self.model.prompt_adaln(timesteps.amax(dim=1))
            prompt_ada=prompt_ada.view(prompt_ada.shape[0],1,-1)
        for block in self.model.blocks:x=block(x,ada,self.local_pe,mask,ctx,ctx_bias,bounds,prompt_ada)
        shift,scale=(self.model.scale_shift_table[None,None]+t_emb[:,:,None]).unbind(2)
        x=self.model.norm_out(x)*(1+scale)+shift
        self.forward_calls+=1
        return self.gather(self.model.proj_out(x))

