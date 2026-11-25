"""Atomic, all-rank full state, portable weights, explicit resumability receipts."""
import dataclasses
import gc
import os
from pathlib import Path
import random
import shutil
import numpy as np
import torch
import torch.distributed as dist
from .common import read, sha, write_json


class Collective:
    def __init__(self, device):
        self.device = device
        self.active = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.active else 0
        self.world = dist.get_world_size() if self.active else 1

    def barrier(self):
        if self.active:
            dist.barrier()

    def broadcast(self, value):
        values = [value]
        if self.active:
            dist.broadcast_object_list(values,src=0,device=self.device)
        return values[0]

    def errors(self, error):
        values = [error]
        if self.active:
            values = [None]*self.world
            dist.all_gather_object(values,error)
        errors = [v for v in values if v]
        if errors:
            raise RuntimeError('Collective operation failed: '+'; '.join(errors))

    def sum(self, value):
        # Neuron collectives use fp32; CPU/Gloo can preserve fp64.
        dtype = torch.float32 if str(self.device).startswith('neuron') else value.dtype
        result = value.to(device=self.device,dtype=dtype)
        if self.active:
            dist.all_reduce(result,op=dist.ReduceOp.SUM)
        return result.cpu()


def rng_state(generator):
    ns = np.random.get_state()
    return dict(python=random.getstate(),numpy=[ns[0],ns[1].tolist(),ns[2],ns[3],ns[4]],
                cpu=torch.get_rng_state(),generator=None if generator is None else generator.get_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state, generator):
    random.setstate(state['python'])
    ns = state['numpy']; np.random.set_state((ns[0],np.array(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4]))
    torch.set_rng_state(state['cpu'])
    if generator is not None and state['generator'] is not None:
        generator.set_state(state['generator'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


class Checkpoints:
    def __init__(self, run, config, binding, collective, event, restore=None):
        self.run = Path(run); self.config = config; self.binding = binding
        self.c = collective; self.event = event; self.restore = Path(restore) if restore else None
        self.receipt = None

    def restore_path(self):
        if self.restore is None:
            return None
        self.receipt = read(self.restore/'complete.json')
        if self.receipt['kind'] != 'full' or self.receipt['binding'] != self.binding:
            raise ValueError('Resume needs a complete full-state checkpoint with identical run binding')
        if self.receipt.get('resume_allowed') is False:
            raise ValueError('Checkpoint is a safety snapshot: '+str(self.receipt.get('unsafe_reason')))
        if self.receipt['world_size'] != self.c.world:
            raise ValueError('Full-state resume requires the saved topology; weights warm-start can reshard')
        record = self.receipt['ranks'][self.c.rank]
        part = self.restore/record['file']
        if sha(part) != record['sha256'] or part.stat().st_size != record['bytes']:
            raise ValueError('Resume shard content changed')
        return part

    def validate_loaded(self, f, ck):
        if ck['binding'] != self.binding or ck['cfg'] != dataclasses.asdict(f['cfg']):
            raise ValueError('Resume configuration/source/input identity changed')
        if ck['step'] != self.receipt['step']:
            raise ValueError('Checkpoint receipt and shard step disagree')

    def restore_extra(self, f, ck):
        restore_rng(ck['all_rng'], f['generator'])
        self.event('full_state_restored',step=ck['step'],updates=ck['runtime']['updates'])
        return ck['runtime'],ck['recovery']

    def _disk(self):
        error = None
        if shutil.disk_usage(self.run).free < self.config.min_free_bytes:
            error = f'rank {self.c.rank}: insufficient disk before checkpoint'
        self.c.errors(error)

    def _weights(self, f, completed):
        from omni_reason_training.core.checkpoint import _save_consolidated
        folder = self.run/'weights'/f'step-{completed:09d}'
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():
            receipt = read(folder/'complete.json')
            if receipt['binding'] != self.binding:
                raise ValueError('Existing weight checkpoint belongs to another binding')
            return receipt
        target = folder/'model.safetensors'
        # Incomplete output is deliberately not overwritten after a failed save.
        self.c.errors('Incomplete weights already exist' if target.exists() else None)
        _save_consolidated(f['model'],target,dict(step=completed+getattr(f['cfg'],'lr_schedule_offset',0),local_step=completed,
            lr_schedule_offset=getattr(f['cfg'],'lr_schedule_offset',0),
            global_step=completed+getattr(f['cfg'],'lr_schedule_offset',0)))
        error = None
        if self.c.rank == 0:
            try:
                with target.open('r+b') as stream:
                    os.fsync(stream.fileno())
                write_json(folder/'complete.json',dict(kind='weights',step=completed,
                    binding=self.binding,world_size=self.c.world,
                    file=target.name,bytes=target.stat().st_size,sha256=sha(target)))
            except Exception as exc:
                error = f'weights receipt: {type(exc).__name__}: {exc}'
        self.c.errors(error); self.c.barrier()
        return read(folder/'complete.json')

    def save(self, f, completed, kind, state):
        self._disk()
        if kind == 'weights':
            result = self._weights(f,completed)
            self.event('weights_complete',step=completed)
            return dict(kind='weights',path=str(self.run/'weights'/f'step-{completed:09d}'/'complete.json'))
        suffix = '-unsafe' if state.get('unsafe_reason') else ''
        folder = self.run/'full-state'/f'step-{completed:09d}{suffix}'
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():
            receipt = read(folder/'complete.json')
            if receipt['binding'] != self.binding:
                raise ValueError('Existing checkpoint binding changed')
            return dict(kind='full',path=str(folder/'complete.json'))
        from omni_reason_training.core.checkpoint import _save_ckpt
        sampler = f['sampler']
        if not hasattr(sampler,'state_dict'):
            raise ValueError('Full resume needs a stateful sampler')
        all_rng = rng_state(f['generator'])
        payload = dict(step=completed,model=f['model'].state_dict(),opt=f['opt'].state_dict(),
            sched=f['sched'].state_dict(),cfg=dataclasses.asdict(f['cfg']),
            rng=all_rng['cpu'],generator_rng=all_rng['generator'],all_rng=all_rng,
            sampler=sampler.state_dict(),nan_skips=f['nan_skips'],spike_skips=f['spike_skips'],
            binding=self.binding,runtime=dict(state),
            runtime_diagnostics=f.get('runtime_diagnostics',{}),
            recovery={k:f[k] for k in ('consecutive_nan','consecutive_spikes')})
        part = folder/f'rank-{self.c.rank:05d}.pt'
        error = None
        wave_size = self.config.writers_per_wave
        for first in range(0,self.c.world,wave_size):
            if first <= self.c.rank < first+wave_size:
                try:
                    if part.exists():
                        raise FileExistsError(part)
                    _save_ckpt(part,payload)
                    with part.open('r+b') as stream:
                        os.fsync(stream.fileno())
                    write_json(part.with_suffix('.json'),dict(rank=self.c.rank,file=part.name,
                        bytes=part.stat().st_size,sha256=sha(part)))
                except Exception as exc:
                    error = f'rank {self.c.rank}: {type(exc).__name__}: {exc}'
            self.c.errors(error)
        del payload
        weights = self._weights(f,completed) if self.config.full_includes_weights else None
        error = None
        if self.c.rank == 0:
            try:
                ranks = [read(folder/f'rank-{r:05d}.json') for r in range(self.c.world)]
                write_json(folder/'complete.json',dict(kind='full',step=completed,updates=state['updates'],
                    binding=self.binding,world_size=self.c.world,ranks=ranks,weights=weights,
                    resume_allowed=not bool(state.get('unsafe_reason')),unsafe_reason=state.get('unsafe_reason')))
            except Exception as exc:
                error = f'full receipt: {type(exc).__name__}: {exc}'
        self.c.errors(error); self.c.barrier()
        self.event('full_state_complete',step=completed,updates=state['updates'])
        gc.collect()
        return dict(kind='full',path=str(folder/'complete.json'))

