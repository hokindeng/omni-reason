"""One-time compact manifest and allocation build; trainer ranks only mmap."""
import argparse
from array import array
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
from .common import bootstrap,read,sha,write_json
from .allocation import create_plan


def length_and_shape(row,root,cfg):
    from tensor_shapes import latent_shape
    from data.packing import pick_pad_bucket
    target=latent_shape(str(Path(root)/row['video_path']))
    refs=tuple(latent_shape(str(Path(root)/r['path'])) for r in row.get('refs',[]))
    sources=tuple(latent_shape(str(Path(root)/r['path'])) for r in row.get('sources',[]))
    natural=sum(s[1]*s[2]*s[3] for s in (target,)+refs+sources)
    if not refs and cfg.null_ref:
        natural+=cfg.null_ref[0]*cfg.null_ref[1]
    packed=pick_pad_bucket(natural,cfg.pad_to_buckets) if cfg.pad_to_buckets else cfg.pad_to or natural
    if packed<natural:
        raise ValueError('Configured padding would truncate a target')
    return packed,(target,refs,sources,packed)


def build(args):
    bootstrap()
    import torch
    from configs import Config
    from build_view import build_view,prepare_manifest
    from indexed_manifest import IndexedRows
    from data.even_sampling import WeightedResumableSampler,family_of
    from data.dataset import V1Dataset
    from data.packing import collate
    from .config import RuntimeConfig
    runtime=RuntimeConfig.load(args.runtime)
    if runtime.sigma_target_lengths=='per_sample_fp32':
        os.environ['OMNI_REASON_ALLOW_BATCH_GT_1']='1'
    cfg=Config.from_yaml(args.h_config);source=Path(cfg.data.train_manifest).resolve()
    if cfg.training.batch_size>1 and (runtime.sigma_target_lengths!='per_sample_fp32' or cfg.training.text_refine_cache):
        raise ValueError('micro>1 requires per_sample_fp32 and text_refine_cache=0')
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    binding_path=build_view(source,output/'manifest',expected_source_sha256=args.source_sha256,expected_rows=args.rows)
    prepared=output/'manifest/prepared.json'
    prepare_manifest(binding_path,prepared,expected_binding_sha256=sha(binding_path))
    binding=read(binding_path)
    rows=IndexedRows(binding['view']['path'],binding['index']['path'],binding['row_count'])
    try:
        family_weights=cfg.training.per_task_sample_weight
        if not family_weights:
            raise ValueError('Declare per_task_sample_weight explicitly; use 1 for all families for uniform replacement draws')
        weights=array('d')
        for row in rows:
            weight=float(family_weights[family_of(row)])
            if not math.isfinite(weight) or weight<=0:
                raise ValueError('Sampling weights must be finite and positive')
            weights.append(weight)
        dp,micro,accum=cfg.parallel.fsdp,cfg.training.batch_size,cfg.training.grad_accum
        batch=dp*micro*accum
        epoch_samples=args.epoch_samples
        if epoch_samples%batch:
            raise ValueError('epoch-samples must be divisible by dp*micro*accum')
        sampler=WeightedResumableSampler(weights,seed=cfg.training.seed,world_size=dp,num_samples=epoch_samples)
        epochs=math.ceil(cfg.training.max_steps*batch/epoch_samples)
        draw=array('I')
        for epoch in range(epochs):
            sampler.set_epoch(epoch);draw.extend(sampler._draw())
        del weights,sampler
        lengths=array('I',[0])*len(rows)
        needed=sorted(set(draw));representatives={}
        def shape(index):
            length,signature=length_and_shape(rows[index],cfg.data.data_root,cfg.data)
            return index,length,signature
        with ThreadPoolExecutor(args.workers) as pool:
            for offset in range(0,len(needed),2048):
                for index,length,signature in pool.map(shape,needed[offset:offset+2048]):
                    lengths[index]=length;representatives.setdefault(signature,index)
        # Exercise actual H dataset/packing for every encountered tensor layout.
        shape_file=output/'shape-check.jsonl'
        import json
        with shape_file.open('x',encoding='utf-8') as stream:
            for index in representatives.values():
                stream.write(json.dumps(rows[index])+'\n')
        dataset=V1Dataset.from_config(cfg,shape_file)
        for position,index in enumerate(representatives.values()):
            if collate([dataset[position]]).tokens.shape[1]!=lengths[index]:
                raise ValueError('Predicted allocation length differs from actual H packing')
        plan=create_plan(output/'allocation',draw,lengths,dp=dp,micro=micro,accum=accum,
            seed=cfg.training.seed,epoch_samples=epoch_samples,manifest_sha256=binding['source']['sha256'],
            sort=not args.no_sort,sampling_weights=dict(family_weights))
        plan.close()
        counts=Counter();uniques=Counter()
        for index,n in Counter(draw).items():
            family=family_of(rows[index]);counts[family]+=n;uniques[family]+=1
        write_json(output/'sampling-audit.json',dict(draws=len(draw),unique_rows=len(needed),
            task_draws=dict(counts),task_unique=dict(uniques),global_batch=batch,
            epochs=epochs,shape_checks=len(representatives),manifest_sha256=binding['source']['sha256']))
        return dict(prepared_manifest=str(prepared),allocation=str(output/'allocation'),global_batch=batch)
    finally:
        rows.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--h-config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--runtime',required=True)
    p.add_argument('--source-sha256',required=True);p.add_argument('--rows',type=int,required=True)
    p.add_argument('--epoch-samples',type=int,required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--no-sort',action='store_true')
    import json
    print(json.dumps(build(p.parse_args())))


if __name__=='__main__':main()

