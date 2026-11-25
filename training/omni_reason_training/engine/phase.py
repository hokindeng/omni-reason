"""Explicit new phase from verified full state, distinct from exact resume."""
import gc
import torch
from .common import read, sha
from .checkpoint import restore_rng


def initialize_phase(f,ck,expected_step,mode='model-and-optimizer'):
    from omni_reason_training.core.checkpoint import relift_local_shards
    if ck['step']!=expected_step:
        raise ValueError('Parent full-state step mismatch')
    if ck['sampler']['world_size']!=f['sampler'].world_size:
        raise ValueError('Parent phase DP topology differs')
    if mode in ('model-only','model-and-rng'):
        if any(v.dtype!=torch.float32 for v in ck['model'].values() if torch.is_tensor(v) and v.is_floating_point()):
            raise ValueError('Model-only full-state initialization requires FP32 masters')
        relift_local_shards({'model':ck['model'],'opt':{'state':{}}},f['model'],f['opt'])
        f['model'].load_state_dict(ck['model'],strict=True)
        if mode=='model-and-rng':
            if 'all_rng' in ck:
                restore_rng(ck['all_rng'],f['generator'])
            else:
                restore_rng(dict(cpu=ck['rng'],generator=ck['generator_rng'],
                    python=ck['recovery']['python_rng'],numpy=ck['recovery']['numpy_rng'],cuda=[]),f['generator'])
        assert not f['opt'].state, 'Fresh-Adam initialization received an initialized optimizer'
        return dict(parent_step=expected_step,optimizer='fresh',
                    optimizer_state_entries=0,rng='parent restored' if mode=='model-and-rng' else 'fresh',
                    sampler='new phase',scheduler='new phase')
    if mode!='model-and-optimizer':
        raise ValueError('Unknown parent initialization mode')
    for field in ('optimizer_mode','betas','weight_decay'):
        old,new=ck['cfg'][field],getattr(f['cfg'],field)
        if field=='betas':old,new=tuple(old),tuple(new)
        if old!=new:
            raise ValueError('Parent optimizer configuration differs: '+field)
    live_groups,saved_groups=f['opt'].param_groups,ck['opt']['param_groups']
    if len(live_groups)!=len(saved_groups) or any(len(a['params'])!=len(b['params']) for a,b in zip(live_groups,saved_groups)):
        raise ValueError('Parent optimizer group layout differs')
    for live,saved in zip(live_groups,saved_groups):
        for key in ('betas','weight_decay','eps'):
            a,b=live[key],saved[key]
            if key=='betas':a,b=tuple(a),tuple(b)
            if a!=b:raise ValueError('Parent optimizer group differs: '+key)
        for p,ident in zip(live['params'],saved['params']):
            state=ck['opt']['state'].get(ident,{})
            if not state:  # Adam initializes unused parameters on their first gradient.
                continue
            value=p.to_local() if hasattr(p,'to_local') else p
            if not all(k in state for k in ('step','exp_avg','exp_avg_sq')):
                raise ValueError('Missing Adam moments/step')
            for key in ('exp_avg','exp_avg_sq'):
                if state[key].shape!=value.shape or state[key].dtype!=value.dtype:
                    raise ValueError('Adam shard shape/dtype changed')
    current_lrs=[(g['lr'],g['initial_lr']) for g in live_groups]
    sampler=f['sampler'].state_dict()
    if sampler['epoch'] or sampler['cursor']:
        raise ValueError('A new phase must start with a fresh sampler')
    relift_local_shards(ck,f['model'],f['opt'])
    f['model'].load_state_dict(ck['model'],strict=True)
    f['opt'].load_state_dict(ck['opt'])
    for group,(lr,initial_lr) in zip(f['opt'].param_groups,current_lrs):
        group['lr'],group['initial_lr']=lr,initial_lr
    if 'all_rng' in ck:
        restore_rng(ck['all_rng'],f['generator'])
    else:
        restore_rng(dict(cpu=ck['rng'],generator=ck['generator_rng'],
            python=ck['recovery']['python_rng'],numpy=ck['recovery']['numpy_rng'],cuda=[]),f['generator'])
    return dict(parent_step=expected_step,optimizer='moments and Adam steps preserved',
                sampler='new phase',scheduler='new phase',first_lrs=[g['lr'] for g in f['opt'].param_groups])


def install(runtime,manifest,mode='model-and-optimizer'):
    """Manifest: step, world_size, and rank records with path/bytes/sha256."""
    record=read(manifest)
    def initialize(f):
        if record['world_size']!=runtime.c.world or len(record['ranks'])!=runtime.c.world:
            raise ValueError('Parent phase world topology differs')
        item=record['ranks'][runtime.c.rank]
        from pathlib import Path
        part=Path(item['path'])
        if part.stat().st_size!=item['bytes'] or sha(part)!=item['sha256']:
            raise ValueError('Parent phase shard hash mismatch')
        for active in runtime.restore_waves():
            if active:
                ck=torch.load(part,map_location='cpu',mmap=True,weights_only=True)
                audit=initialize_phase(f,ck,record['step'],mode)
                runtime.event('parent_phase_initialized',**audit)
                if mode=='model-and-rng':
                    observed=[False]
                    def first_update(optimizer,args,kwargs):
                        if observed[0]:return
                        observed[0]=True
                        steps=sorted({float(s['step']) for s in optimizer.state.values() if 'step' in s})
                        dtypes=sorted({str(s[k].dtype) for s in optimizer.state.values()
                                       for k in ('exp_avg','exp_avg_sq') if k in s})
                        assert steps==[1.0] and dtypes==['torch.float32'], (steps,dtypes)
                        runtime.event('fresh_adam_first_update',adam_steps=steps,moment_dtypes=dtypes)
                    f['opt'].register_step_post_hook(first_update)
                del ck;gc.collect()
    runtime.phase_initializer=initialize

