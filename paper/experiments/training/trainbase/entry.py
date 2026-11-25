"""Cold entry only. Never replace modules inside an already-running trainer."""
import ast
import importlib
import inspect
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from .common import CORE, ROOT, bootstrap, code_identity, read, sha, verify_sources, write_json
from .config import RuntimeConfig, floor_cosine
from .fit_patch import patch_fit, patch_training_step


def identity(path):
    stat=Path(path).stat()
    return [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]


def bind_file(path):
    path=Path(path).resolve();before=identity(path);digest=sha(path)
    if identity(path)!=before:
        raise ValueError('Input changed during binding: '+str(path))
    return dict(path=str(path),identity=before,sha256=digest)


def verify_patches():
    count=verify_sources()
    source=(CORE/'training/train.py').read_text(encoding='utf-8')
    nodes={n.name:n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    for name,patch in [('fit',patch_fit),('training_step',patch_training_step)]:
        compile(patch(ast.get_source_segment(source,nodes[name])+'\n'),'<'+name+'>','exec')
    return dict(pinned_files=count,anchored_functions=['fit','training_step'])


def prepare(run,hconfig,runtime_path,init_weights=None,parent_phase=None,parent_mode='model-and-optimizer'):
    verify_patches();bootstrap()
    from configs import Config
    runtime=RuntimeConfig.load(runtime_path)
    if runtime.sigma_target_lengths=='per_sample_fp32':
        os.environ['OMNI_REASON_ALLOW_BATCH_GT_1']='1'
    h=Config.from_yaml(hconfig)
    if h.training.batch_size>1:
        if runtime.sigma_target_lengths!='per_sample_fp32' or h.training.text_refine_cache:
            raise ValueError('micro>1 requires per_sample_fp32 sigma lengths and text_refine_cache=0; use the bounded CPU connector cache')
    if h.data.num_workers:
        raise ValueError('Exact sampler resume requires data.num_workers=0; use the separate NVMe prefetcher')
    if h.training.save_every:
        raise ValueError('Set H training.save_every=0; all save cadence is in runtime.checkpoint')
    if runtime.cache.connector_metadata and h.model.text_refine!='frozen_connector':
        raise ValueError('Cached connector outputs require model.text_refine=frozen_connector')
    run=Path(run).resolve();run.mkdir(parents=True,exist_ok=False)
    inputs={name:bind_file(path) for name,path in [('h_config',hconfig),('runtime',runtime_path),
        ('source_manifest',h.data.train_manifest)]}
    for name,path in [('init_weights',init_weights),('parent_phase',parent_phase),
                      ('empty_prompt',runtime.empty_prompt),('prepared_manifest',runtime.prepared_manifest),
                      ('base_weights',getattr(h.vae,'checkpoint_path',None))]:
        if path:inputs[name]=bind_file(path)
    if runtime.allocation:
        from .allocation import Plan
        plan=Plan(runtime.allocation);inputs['allocation']=bind_file(Path(runtime.allocation)/'plan.json')
        if plan.proof['manifest_sha256']!=inputs['source_manifest']['sha256']:
            raise ValueError('Allocation manifest binding differs')
        if len(plan.assigned)<h.training.max_steps*plan.proof['global_batch']:
            raise ValueError('Allocation does not cover the configured training horizon')
        plan.close()
    if runtime.cache.connector_metadata:
        inputs['connector_index']=bind_file(Path(runtime.cache.connector_metadata)/'connector-index.sqlite')
    config=dict(schema='training-run-binding-v1',inputs=inputs,code=code_identity(),
        parent_mode=parent_mode,
        sources_sha256=sha(ROOT/'provenance/source-pins.json'),
        environment={k:os.environ.get(k,default) for k,default in [('GEMMA_PAD_SIDE','compact'),('TEXT_NO_MASK','0')]})
    write_json(run/'bundle.json',config)
    return config


def launch(run,session,restore=None):
    import re
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',session):
        raise ValueError('Invalid session name')
    if __debug__ is False:
        raise RuntimeError('Do not disable pinned H assertions with python -O')
    verify_patches();bootstrap()
    run=Path(run).resolve();bundle=read(run/'bundle.json')
    if bundle['code']!=code_identity() or bundle['sources_sha256']!=sha(ROOT/'provenance/source-pins.json'):
        raise ValueError('Code changed after preparation; create a new run bundle')
    activation=read(run/'activation.json') if (run/'activation.json').exists() else None
    if activation and activation['bundle_sha256']!=sha(run/'bundle.json'):
        raise ValueError('Activation belongs to a different run bundle')
    restore_receipt=read(Path(restore)/'complete.json') if restore else None
    from_resume_weights=restore_receipt is not None and restore_receipt.get('weights') is not None
    for name,record in bundle['inputs'].items():
        if from_resume_weights and name in ('init_weights','parent_phase'):
            continue
        expected=activation['identities'][name] if activation else record['identity']
        if identity(record['path'])!=expected:
            raise ValueError('Prepared input changed: '+name)
    for name,value in bundle['environment'].items():
        if name in os.environ and os.environ[name]!=value:
            raise ValueError('Conditioning environment drift: '+name)
        os.environ[name]=value
    config=RuntimeConfig.load(bundle['inputs']['runtime']['path'])
    if config.sigma_target_lengths=='per_sample_fp32':
        os.environ['OMNI_REASON_ALLOW_BATCH_GT_1']='1'
    rank=int(os.environ.get('RANK','0'))
    output=run/'sessions'/session;output.mkdir(parents=True,exist_ok=True)
    stream=(output/f'rank-{rank:05d}.jsonl').open('x',encoding='utf-8',buffering=1)
    def event(kind,**values):
        stream.write(json.dumps(dict(event=kind,rank=rank,time=time.time(),**values))+'\n')
    import torch
    torch.set_num_threads(config.num_threads)
    # Keep the frozen H runtime's package bridge for Neuron's bundled install.
    import super_omni.trainer as trainer
    import super_omni.trainer.model_loader as model_loader
    import sys
    sys.modules['ltx_trainer']=trainer;sys.modules['ltx_trainer.model_loader']=model_loader
    import cli
    tr=importlib.import_module('training.train')
    from .runtime import Runtime
    from .allocation import Plan, PlannedSampler, stable_stream
    from .conditioning import collate_conditioned
    loader_state={};runtime=Runtime(tr,run,config,dict(bundle_sha256=sha(run/'bundle.json')),event,loader_state,restore)
    # Runtime must share the same dictionary filled later by the loader factory.
    runtime.loader=loader_state
    if config.prepared_manifest:
        from manifest_runtime import install
        prepared=activation['prepared_manifest'] if activation else bundle['inputs']['prepared_manifest']
        install(prepared['path'],expected_prepared_sha256=prepared['sha256'])
    if config.cache.enabled:
        from .cache import install
        cache=install(config.cache.root,config.cache.max_bytes,config.cache.min_free_bytes)
        from local_data_runtime import install as install_local
        install_local()
        if config.cache.connector_metadata:
            from .conditioning import install as install_context
            runtime.context_store=install_context(cache,config.cache,event)
    if config.selective_fsdp_pack:
        from .common import module
        module('base_selective_pack',ROOT/'vendor/h/overlays/2026-09-25_selective-fsdp-pack.py').install()
    plan=Plan(config.allocation) if config.allocation else None
    from data.dataset import V1Dataset
    raw_get=V1Dataset.__getitem__
    def get_item(dataset,index):
        example=raw_get(dataset,index)
        row=dataset.rows[index]
        from data.even_sampling import family_of
        example.baseline_sample=dict(row_index=int(index),task=family_of(row),id=row.get('id',row.get('sample_id')),
                                     packed_length=int(example.tokens.shape[0]))
        return example
    V1Dataset.__getitem__=get_item
    native_loader=cli._make_loader
    def make_loader(cfg,dataset,mesh,collate):
        dp=mesh['dp'].size() if mesh is not None else 1
        dp_rank=mesh['dp'].get_local_rank() if mesh is not None else 0
        micro,accum=cfg.training.batch_size,cfg.training.grad_accum
        def checked(examples):
            batch=collate_conditioned(examples,collate)
            sampler=loader_state['sampler']
            start=sampler.epoch*sampler.epoch_len+sampler.cursor
            for j,example in enumerate(examples):
                info=dict(example.baseline_sample,position=start+dp_rank+j*dp)
                if plan is not None:
                    if plan.assigned[info['position']]!=info['row_index'] or plan.lengths[info['row_index']]!=info['packed_length']:
                        raise ValueError('Actual dataset row/packing differs from prepared allocation')
                    info['original_draw_position']=plan.source_position(info['position'])
                runtime.samples.append(info)
            return batch
        if plan is not None:
            for key,value in [('dp',dp),('micro',micro),('accum',accum),('seed',cfg.training.seed),('row_count',len(dataset))]:
                if plan.proof[key]!=value:
                    raise ValueError('Allocation topology/data/config differs: '+key)
            if plan.proof['sampling_weights'] is not None and plan.proof['sampling_weights']!=cfg.training.per_task_sample_weight:
                raise ValueError('Allocation sampling weights differ from H configuration')
            from torch.utils.data import DataLoader
            loader=DataLoader(dataset,batch_size=micro,sampler=PlannedSampler(plan,dp_rank),num_workers=0,collate_fn=checked)
        else:
            loader=native_loader(cfg,dataset,mesh,checked)
        if loader.num_workers or not hasattr(loader.sampler,'state_dict'):
            raise ValueError('Use a prepared plan or H per_task_sample_weight with num_workers=0 for exact resume')
        if len(loader.sampler)%micro:
            raise ValueError('Each DP epoch must contain whole local microbatches')
        for name,batches in config.diagnostics.groups.items():
            if any(len(b)!=dp*micro or any(i>=len(dataset) for i in b) for b in batches):
                raise ValueError('Probe group '+name+' needs dp*micro valid rows per global microbatch')
        loader_state.update(dataset=dataset,dp_rank=dp_rank,dp_size=dp,micro=micro,sampler=loader.sampler)
        return loader
    cli._make_loader=make_loader
    tr._stream=stable_stream;tr._base=runtime
    if config.scheduler=='floor_cosine':
        tr._warmup_cosine=lambda s,w,t:floor_cosine(s,w,t,config.min_lr_ratio,config.warmup_start_ratio,config.cosine_decay_start)
    exec(compile(patch_fit(inspect.getsource(tr.fit)),'<baseline-H-fit>','exec'),tr.__dict__)
    exec(compile(patch_training_step(inspect.getsource(tr.training_step)),'<baseline-H-training-step>','exec'),tr.__dict__)
    tr._repl_drift_diag=runtime.drift
    patched_fit=tr.fit
    def fit(model,batches,cfg,consolidated_dir=None,**kwargs):
        from .diagnostics import local
        device=local(next(model.parameters())).device
        runtime.setup(model,device);runtime.install_signals()
        if 'parent_phase' in bundle['inputs'] and restore is None:
            from .phase import install
            install(runtime,bundle['inputs']['parent_phase']['path'],bundle['parent_mode'])
        if config.empty_prompt:
            empty=torch.load(config.empty_prompt,map_location='cpu',weights_only=True)
            refiner=kwargs['text_refiner']
            if refiner is None:
                raise ValueError('Configured empty extractor needs frozen text refiner')
            with torch.no_grad():
                runtime.empty_context,mask=refiner(empty['video_prompt_embeds'].unsqueeze(0).to(device,dtype=getattr(torch,cfg.dtype)),
                    empty['prompt_attention_mask'].unsqueeze(0).to(device))
            if mask is not None or not torch.isfinite(runtime.empty_context).all():
                raise ValueError('Invalid empty connector context')
        event('run_start',binding=runtime.binding,runtime=config.asdict(),world_size=runtime.c.world,
              global_batch=loader_state['dp_size']*cfg.batch_size*cfg.grad_accum)
        try:
            yield from patched_fit(model,batches,cfg,consolidated_dir=consolidated_dir,**kwargs)
        finally:
            stream.close()
    tr.fit=fit
    args=['train',bundle['inputs']['h_config']['path'],'--ckpt-dir',str(run/'checkpoints')]
    if from_resume_weights:
        weight=restore_receipt['weights']
        weight_path=run/'weights'/f"step-{restore_receipt['step']:09d}"/weight['file']
        if sha(weight_path)!=weight['sha256']:
            raise ValueError('Resume bootstrap consolidated weights hash mismatch')
        args+=['--init-weights',str(weight_path)]
    elif 'init_weights' in bundle['inputs']:
        args+=['--init-weights',bundle['inputs']['init_weights']['path']]
    if restore is None:
        args+=['--no-resume']
    cli._handle_train(cli.build_parser().parse_args(args))

