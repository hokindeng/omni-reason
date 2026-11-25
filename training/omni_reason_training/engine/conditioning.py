"""Frozen text conditioning shared by training and diagnostic probes."""
import torch

def collate_conditioned(examples,collate):
    flags=[getattr(e,'connector_cached',False) for e in examples]
    if all(flags):
        batch=collate(examples);batch.context_mask=None;batch.connector_ready=True
        return batch
    if not any(flags):
        return collate(examples)
    # Cached connector and extractor tensors need not have the same width.
    # Carry separate text inputs until the frozen refiner makes them compatible.
    import dataclasses
    batch=collate([dataclasses.replace(e,text=None,text_mask=None) for e in examples])
    batch.connector_inputs=[]
    for example,cached in zip(examples,flags):
        single=collate([example])
        batch.connector_inputs.append((single.context,None if cached else single.context_mask,cached))
    return batch

def prepare_batch(batch,refiner,dtype,device):
    inputs=getattr(batch,'connector_inputs',None)
    if inputs is None:
        return
    if refiner is None:
        raise ValueError('Mixed cached/extractor input requires the configured frozen text refiner')
    contexts=[]
    with torch.no_grad():
        for context,mask,cached in inputs:
            if context is None:
                raise ValueError('A batch cannot mix conditioned and unconditioned examples')
            context=context.to(device=device,dtype=dtype)
            mask=None if mask is None else mask.to(device)
            if not cached:
                context,mask=refiner(context,mask)
            if mask is not None:
                raise ValueError('Frozen connector must consume its mask')
            contexts.append(context)
    batch.context=torch.cat(contexts,dim=0);batch.context_mask=None;batch.connector_ready=True
    del batch.connector_inputs
