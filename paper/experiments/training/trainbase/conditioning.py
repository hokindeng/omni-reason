"""Cache validation and identical conditioning for training and group probes."""
import collections
import hashlib
import pickle
from pathlib import Path
import sqlite3
import torch


class ContextUnavailable(Exception):
    pass


class ContextStore:
    def __init__(self,cache,config,client=None):
        import boto3
        from botocore.config import Config
        self.cache,self.config = cache,config
        self.db = sqlite3.connect((Path(config.connector_metadata)/'connector-index.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        self.client = client or boto3.client('s3',region_name=config.region,
            config=Config(connect_timeout=5,read_timeout=20,retries={'mode':'standard','total_max_attempts':2}))
        self.values=collections.OrderedDict();self.counts=collections.Counter();self.reasons=collections.Counter()

    def lookup(self,path):
        row=self.db.execute('SELECT object_key,bytes,sha256,prompt_sha256,source_sha256,version FROM features WHERE text_path=?',(path,)).fetchone()
        if row is None:
            raise ContextUnavailable('not_in_published_index')
        return dict(zip(('key','bytes','sha256','prompt_sha256','source_sha256','version'),row))

    def load(self,row):
        from botocore.exceptions import BotoCoreError,ClientError
        self.counts['requests']+=1
        path=row['text_path'];spec=self.lookup(path)
        if hashlib.sha256(row['caption'].encode()).hexdigest()!=spec['prompt_sha256']:
            raise ContextUnavailable('caption_identity_mismatch')
        if path in self.values:
            self.counts['memory_hits']+=1;self.values.move_to_end(path)
            return self.values[path]
        args=dict(Bucket=self.config.bucket,Key=spec['key'])
        if spec['version'] is not None:
            args['VersionId']=spec['version']
        try:
            data,origin=self.cache.load_connector(self.client,spec,**args)
        except ClientError as exc:
            raise ContextUnavailable('s3_'+exc.response['Error']['Code']) from exc
        except BotoCoreError as exc:
            raise ContextUnavailable(type(exc).__name__) from exc
        except (RuntimeError,EOFError,pickle.UnpicklingError,ValueError) as exc:
            raise ContextUnavailable('invalid_tensor_serialization_or_sha') from exc
        if not isinstance(data,dict) or data.get('text_format')!='connector':
            raise ContextUnavailable('text_format_mismatch')
        context=data.get('video_prompt_embeds');mask=data.get('prompt_attention_mask')
        n,d=self.config.context_tokens,self.config.context_width
        if not (torch.is_tensor(context) and tuple(context.shape)==(n,d) and context.dtype==torch.bfloat16
                and torch.isfinite(context).all() and torch.is_tensor(mask) and tuple(mask.shape)==(n,)
                and mask.dtype==torch.float32 and bool(torch.all(mask==1))):
            raise ContextUnavailable('tensor_contract_mismatch')
        self.counts[origin+'_reads']+=1;self.counts[origin+'_bytes']+=spec['bytes']
        value=(context.float(),mask)
        self.values[path]=value
        while len(self.values)>self.config.connector_entries:
            self.values.popitem(last=False)
        return value

    def status(self):
        return dict(counts=dict(self.counts),fallback_reasons=dict(self.reasons),entries=len(self.values))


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
                raise ValueError('H prohibits mixed conditioned/unconditioned examples')
            context=context.to(device=device,dtype=dtype)
            mask=None if mask is None else mask.to(device)
            if not cached:
                context,mask=refiner(context,mask)
            if mask is not None:
                raise ValueError('Frozen connector must consume its mask')
            contexts.append(context)
    batch.context=torch.cat(contexts,dim=0);batch.context_mask=None;batch.connector_ready=True
    del batch.connector_inputs


def install(cache,config,event):
    from data.dataset import V1Dataset
    store=ContextStore(cache,config)
    original_text,original_build=V1Dataset._text_for,V1Dataset._build
    def text_for(dataset,row):
        if row.get('text_path') is None:
            dataset._connector_cached=False
            return original_text(dataset,row)
        try:
            value=store.load(row);dataset._connector_cached=True
            return value
        except ContextUnavailable as exc:
            store.counts['fallbacks']+=1;store.reasons[str(exc)]+=1
            dataset._connector_cached=False
            event('online_connector_fallback',text_path=row['text_path'],reason=str(exc))
            return original_text(dataset,row)
    def build(dataset,*args,**kwargs):
        value=original_build(dataset,*args,**kwargs)
        value.connector_cached=dataset._connector_cached
        return value
    V1Dataset._text_for,V1Dataset._build=text_for,build
    return store

