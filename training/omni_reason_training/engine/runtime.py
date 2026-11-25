"""Lifecycle and diagnostics around the original training math."""
import copy
import gc
import hashlib
import json
import math
import signal
import shutil
import time
from pathlib import Path
import torch
import torch.distributed as dist
from .checkpoint import Checkpoints, Collective, rng_state, restore_rng
from .common import write_json
from .conditioning import prepare_batch
from .control import Control, submit
from .diagnostics import Geometry, group_metrics, local, probe_groups, projection_metrics
from .update_diagnostics import adam_prediction,adam_audit_metrics,exact_update_metrics


class Runtime:
    def __init__(self,tr,run,config,binding,event,loader=None,restore=None):
        self.tr,self.run,self.cfg,self.binding,self.event=tr,Path(run),config,binding,event
        self.loader=loader or {};self.restore=restore;self.c=None;self.ck=None
        self.state={'updates':0,'nonfinite_gradient_skips':0,'last_norm':None,
                    'gradient_projection':None,'projection_attempt':None,'adjacent_projection_cosine':None}
        self.geometry=None;self.sync=lambda:None
        self.pending_start=None;self.delta=None;self.last_delta_attempt=None;self.last_delta_update=None
        self.previous=None;self.empty_context=None;self.spike_abort=False;self.signal_requested=False
        self.active_probe=False;self.control=Control(run)
        self.diagnostic_seconds=0.;self.loading_seconds=0.;self.started=0.
        self.prepared=False;self.probe_factory=None
        self.run_started=time.monotonic();self.samples=[];self.branches=[]
        self.pending_safety=None
        self.same_gradient=None;self.paired_records=[];self.paired_due=False

    def setup(self,model,device):
        self.c=Collective(device)
        self.ck=Checkpoints(self.run,self.cfg.checkpoint,self.binding,self.c,self.event,self.restore)

    def install_signals(self):
        def request_stop(signum,frame):
            self.signal_requested=True
        signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)

    def restore_path(self):
        return self.ck.restore_path()

    def initialize(self,f):
        """Called after optimizer creation; optional phase import is installed by entry."""
        if getattr(self,'phase_initializer',None) is not None and self.restore is None:
            self.phase_initializer(f)

    def validate_loaded(self,f,ck):
        self.ck.validate_loaded(f,ck)

    def restore_extra(self,f,ck):
        state,recovery=self.ck.restore_extra(f,ck)
        self.state.update(state)
        diagnostic=ck.get('runtime_diagnostics',{})
        self.pending_start=diagnostic.get('pending_start')
        self.delta=diagnostic.get('delta')
        self.last_delta_attempt=diagnostic.get('last_delta_attempt')
        self.last_delta_update=diagnostic.get('last_delta_update')
        return recovery

    def diagnostic_state(self):
        return dict(pending_start=self.pending_start,delta=self.delta,
                    last_delta_attempt=self.last_delta_attempt,last_delta_update=self.last_delta_update)

    def restore_waves(self):
        for first in range(0,self.c.world,self.cfg.checkpoint.writers_per_wave):
            yield first <= self.c.rank < first+self.cfg.checkpoint.writers_per_wave
            self.c.barrier()

    @staticmethod
    def collect_garbage():
        gc.collect()

    def incomplete_boundary(self,step):
        raise RuntimeError(f'Training requested a save inside incomplete attempt {step+1}; '
                           'no resumable checkpoint was mislabeled; use the last complete receipt')

    def nonfinite_loss(self,f):
        self.event('nonfinite_loss',attempt=f['step']+1,nan_skips=f['nan_skips'])
        if self.cfg.loss_nonfinite=='error':
            # No optimizer update occurred in this attempt. Restore the start
            # sampler/RNG and discard partial accumulation before snapshotting.
            f['opt'].zero_grad(set_to_none=True)
            f['sampler'].load_state_dict(self.attempt_start_sampler)
            restore_rng(self.attempt_start_rng,f['generator'])
            self.state['unsafe_reason']='nonfinite_loss_attempt_'+str(f['step']+1)
            f['runtime_diagnostics']=self.diagnostic_state()
            saved=self.ck.save(f,f['step'],'full',self.state)
            self.event('nonfinite_loss_snapshot',completed_attempt=f['step'],checkpoint=saved)
            raise RuntimeError('Nonfinite loss; start-of-attempt sampler/RNG restored and full state saved')

    def load_start(self):
        self.load_started=time.perf_counter()

    def load_end(self):
        self.loading_seconds+=time.perf_counter()-self.load_started

    def prepare_batch(self,batch,refiner,dtype,device):
        prepare_batch(batch,refiner,dtype,device)

    def observe_training_input(self,f):
        if self.paired_due:
            batch=copy.copy(f['batch']);batch.context=f['_ctx'];batch.context_mask=f['_ctx_mask']
            batch.connector_ready=True
            self.paired_records.append((batch,rng_state(f['generator'])))

    def dropped_context(self,context):
        if self.empty_context is None:
            return None,None
        return self.empty_context.expand(context.shape[0],-1,-1),None

    def observe_context(self,dropped,conditioned):
        if not self.active_probe:
            self.branches.append('none' if not conditioned else 'empty' if dropped else 'text')

    def target_lengths(self,mask):
        if self.cfg.sigma_target_lengths=='native':
            return int(mask[0].sum().item())
        return mask.float().sum(dim=1)

    def _build_geometry(self,f):
        tp=dist.get_world_size(f['_tp_group']) if f['_tp_group'] is not None and self.c.active else 1
        if self.cfg.tp_replica_sync and tp>1:
            from omni_reason.parallel import replica_sync as syncmod
            self.sync=syncmod.ReplicaGradientSync(f['model'].parameters(),f['_tp_group'],f['_tp_shard_ids'])
        d=self.cfg.diagnostics
        if d.projection_every or d.groups or d.same_batch_first or d.same_batch_every or d.adam_audit_first:
            self.geometry=Geometry(f['model'],self.c.world,f['_tp_shard_ids'],tp,self.c.rank,d.dimensions,d.projection_seed)
            saved=self.state['gradient_projection']
            self.previous=None if saved is None else torch.tensor(saved)
            self.event('projection_contract',dimensions=d.dimensions,seed=d.projection_seed,
                coordinates_sha256=self.geometry.signature,position='after SP and TP sync, before gradient clipping',
                cpu_bytes_per_full_local_gradient=self.geometry.total*4,
                semantics='sparse fixed-coordinate estimator; group probes use exact full gradients')
            layout=json.dumps(self.geometry.layout,sort_keys=True)
            self.event('geometry_contract',schema='logical-parameter-geometry-v2',
                layout_sha256=hashlib.sha256(layout.encode()).hexdigest(),layout=self.geometry.layout,
                strided_shards_counted=True)
        self.prepared=True

    def before(self,f):
        self.started=time.perf_counter();self.loading_seconds=self.diagnostic_seconds=0.
        self.samples=[];self.branches=[];self.used_lrs=[g['lr'] for g in f['opt'].param_groups]
        if not self.prepared:
            self._build_geometry(f)
        d=self.cfg.diagnostics;upcoming=self.state['updates']+1
        self.pending_start=None;self.same_gradient=None;self.paired_records=[]
        self.paired_due=(upcoming<=d.paired_loss_first or
                         bool(d.paired_loss_every and upcoming%d.paired_loss_every==0))
        group_due=(f['step']==0 and d.group_at_start or
                   d.group_every_updates>0 and upcoming%d.group_every_updates==0 or
                   d.group_at_end and f['step']+1==f['steps'])
        if d.groups and group_due:
            self.pending_start=self.probe(f,'start' if f['step']==0 else 'pre_update',completed=f['step'])
        self.attempt_start_rng=rng_state(f['generator'])
        self.attempt_start_sampler=f['sampler'].state_dict().copy()

    def batches(self,name,groups=None):
        if self.probe_factory:
            yield from self.probe_factory(name)
            return
        from omni_reason._vendor.reason.data.packing import collate
        from .conditioning import collate_conditioned
        dataset=self.loader['dataset'];rank=self.loader['dp_rank'];dp=self.loader['dp_size']
        for indices in (self.cfg.diagnostics.groups if groups is None else groups)[name]:
            yield collate_conditioned([dataset[i] for i in indices[rank::dp]],collate)

    def _backward(self,f,batch,scale):
        self.prepare_batch(batch,f['text_refiner'],f['dtype'],f['device'])
        self.tr._cast_batch_(batch,f['dtype'],f['device'])
        ctx,mask=batch.context,batch.context_mask
        if f['text_refiner'] is not None and ctx is not None and not getattr(batch,'connector_ready',False):
            ctx,mask=f['text_refiner'](ctx,mask)
        extra={}
        if f['_task_loss'] is not None:
            extra=dict(task_loss=f['_task_loss'],aux_kinds=batch.aux_kinds,
                       aux_mask=batch.aux_mask,target_shapes=batch.target_shapes,metrics={})
        loss=self.tr.training_step(f['model'],batch.tokens,batch.positions,batch.denoise_mask,
            noiser=f['noiser'],sigma_kind=f['sigma_kind'],sigma_alpha_low=f['cfg'].sigma_bimodal_alpha_low,
            mask=batch.attention_mask,context=ctx,context_mask=mask,roles=batch.roles,
            role_position_ids=batch.role_position_ids,alignments=batch.alignments,modality_ids=batch.modality_ids,
            bounds=None if batch.bound_min is None else (batch.bound_min,batch.bound_max),
            text_dropout_p=f['text_dropout_p'],generator=f['generator'],**extra)
        if not self.tr._all_ranks_finite(loss):
            raise RuntimeError('Nonfinite diagnostic loss')
        (loss*scale).backward()
        return float(loss.detach())

    def _probe_sync(self,f):
        if f['_sp_mesh'] is not None:
            from omni_reason.parallel.sp import reduce_sp_grads
            reduce_sp_grads(f['model'],f['_sp_mesh'])
        self.sync()

    def probe(self,f,reason,completed):
        started=time.perf_counter();self.active_probe=True
        sampler_before=f['sampler'].state_dict().copy()
        try:
            vectors=probe_groups(self.geometry,f['generator'],self.cfg.diagnostics.groups,self.batches,
                lambda b,s:self._backward(f,b,s),lambda:self._probe_sync(f),self.cfg.diagnostics.probe_seed)
            if self.cfg.diagnostics.probe_sets:
                self.event('fixed_sentinel_probe',**group_metrics(self.geometry,vectors,None,self.c.sum),
                    model_completed_attempts=completed,model_effective_updates=self.state['updates'],
                    protocol='fixed task-balanced sentinel; not a population gradient')
                del vectors
                d=self.cfg.diagnostics
                cycle=0 if completed==0 else (self.state['updates']+1)//d.group_every_updates
                specification=d.probe_sets[cycle]
                vectors={};repeatability={}
                for lane,design in specification.items():
                    groups=design['groups'];seeds=design['seeds']
                    samples=probe_groups(self.geometry,f['generator'],groups,
                        lambda name:self.batches(name,groups),lambda b,s:self._backward(f,b,s),
                        lambda:self._probe_sync(f),seeds)
                    stats=group_metrics(self.geometry,samples,None,self.c.sum)
                    repeatability[lane]=dict(names=stats['names'],cosine=stats['cosine'],norms=stats['norms'],
                        rows_per_replicate=design['rows_per_replicate'],
                        interpretation='2 independent data draws x 2 RNG seeds; descriptive repeatability, not a confidence interval')
                    mean=next(iter(samples.values())).clone()
                    for value in list(samples.values())[1:]:mean.add_(value)
                    mean.div_(len(samples));vectors[lane]=mean
                    del samples
                self.event('group_probe_repeatability',cycle=cycle,model_completed_attempts=completed,
                    groups=repeatability,sampling='task probability proportional to row count times training per-row weight; uniform rows within task')
        finally:
            self.active_probe=False;self.diagnostic_seconds+=time.perf_counter()-started
        if f['sampler'].state_dict()!=sampler_before:
            raise RuntimeError('Diagnostic changed the training sampler')
        return dict(vectors=vectors,reason=reason,model_completed_attempts=completed,
                    model_effective_updates=self.state['updates'])

    def emit_probe(self,probe):
        started=time.perf_counter()
        vectors=probe['vectors'];metadata={k:v for k,v in probe.items() if k!='vectors'}
        self.event('group_gradient_probe',**metadata,
            **group_metrics(self.geometry,vectors,self.delta,self.c.sum),
            actual_delta_attempt=self.last_delta_attempt,actual_delta_update=self.last_delta_update,
            protocol='probe gradient at theta_before versus the immediately following actual update; probe batch differs from omni_reason_training.core batch')
        self.diagnostic_seconds+=time.perf_counter()-started

    def before_clip(self,f):
        self.sync()
        d=self.cfg.diagnostics
        upcoming=self.state['updates']+1
        if (upcoming<=d.same_batch_first or upcoming<=d.adam_audit_first or self.pending_start is not None or
                d.same_batch_every and upcoming%d.same_batch_every==0):
            started=time.perf_counter();self.same_gradient=self.geometry.capture(gradients=True)
            self.diagnostic_seconds+=time.perf_counter()-started
        if d.projection_every and (f['step']+1)%d.projection_every==0:
            started=time.perf_counter();current=self.geometry.project()
            self.state['adjacent_projection_cosine']=projection_metrics(current,self.previous,self.c.sum)
            self.state['previous_projection_attempt']=self.state['projection_attempt']
            self.state['gradient_projection']=current.tolist();self.state['projection_attempt']=f['step']+1
            self.previous=current;self.diagnostic_seconds+=time.perf_counter()-started

    def optimizer_step(self,f):
        d=self.cfg.diagnostics;next_update=self.state['updates']+1
        capture=self.same_gradient is not None or self.pending_start is not None
        started=time.perf_counter()
        before=self.geometry.capture() if capture else None
        prediction=adam_prediction(self.geometry,f['opt'],before) if next_update<=d.adam_audit_first else None
        self.diagnostic_seconds+=time.perf_counter()-started
        f['opt'].step();self.state['updates']=next_update
        if capture:
            started=time.perf_counter();after=self.geometry.capture();self.delta=after-before
            self.last_delta_attempt,self.last_delta_update=f['step']+1,next_update
            if self.same_gradient is not None:
                metrics=exact_update_metrics(self.geometry,self.same_gradient,self.delta,self.c.sum)
                metrics['training_clip_norm']=float(f['grad_norm']) if f['grad_norm'] is not None else None
                metrics['projection_norm_estimator']='not used for these exact metrics'
                self.event('same_batch_update',attempt=f['step']+1,update=next_update,**metrics)
                if prediction is not None:
                    expected,decay,steps=prediction
                    audit=adam_audit_metrics(self.geometry,self.same_gradient,before,after,expected,decay,self.c.sum)
                    self.event('adam_rule_audit',attempt=f['step']+1,update=next_update,adam_steps=steps,**audit)
                    if not audit['adam_rule_pass']:raise RuntimeError('Actual Adam step differs from independent FP32 rule audit')
                self.same_gradient=None
            self.diagnostic_seconds+=time.perf_counter()-started
        if self.paired_due:self.paired_loss(f)

    def paired_loss(self,f):
        started=time.perf_counter();saved_rng=rng_state(f['generator'])
        gradients=[p.grad for p in self.geometry.params];self.active_probe=True
        try:
            for p in self.geometry.params:p.grad=None
            losses=[]
            for batch,state in self.paired_records:
                restore_rng(state,f['generator'])
                losses.append(self._backward(f,batch,1/len(self.paired_records)))
            self._probe_sync(f)
            before=float(torch.stack(f['micro_losses']).mean().cpu())
            means=self.c.sum(torch.tensor([before,sum(losses)/len(losses)],dtype=torch.float64))/self.c.world
            self.event('paired_training_loss',attempt=f['step']+1,update=self.state['updates'],
                before=float(means[0]),after=float(means[1]),change=float(means[1]-means[0]),
                protocol='same training examples and per-microbatch RNG; forward/backward replay; restored RNG and gradients')
        finally:
            for p,g in zip(self.geometry.params,gradients):p.grad=g
            restore_rng(saved_rng,f['generator']);self.active_probe=False;self.paired_records=[]
            self.diagnostic_seconds+=time.perf_counter()-started

    def after_update(self,f):
        norm=f['grad_norm'];self.state['last_norm']=None if norm is None else float(norm)
        if norm is not None and not math.isfinite(norm):
            self.state['nonfinite_gradient_skips']+=1
            if self.cfg.safety.stop_on_nonfinite_gradient:
                self.pending_safety='nonfinite_gradient'
        history=self.state.setdefault('rolling_spikes',[])
        history.append(bool(f['_spike']))
        del history[:-self.cfg.safety.rolling_spike_window]
        safety=self.cfg.safety
        if safety.max_spikes_in_window is not None and sum(history)>safety.max_spikes_in_window:
            self.pending_safety='rolling_spike_limit'
        if safety.max_consecutive_spikes is not None and f['consecutive_spikes']>=safety.max_consecutive_spikes:
            self.pending_safety='consecutive_spike_limit'
        if self.pending_start is not None and self.last_delta_attempt==f['step']+1:
            self.emit_probe(self.pending_start);self.pending_start=None

    def drift(self,model,step):
        d=self.cfg.diagnostics
        if not d.drift_every or (step+1)%d.drift_every or not self.c.active:
            return
        group,sharded=self.tr.tp_shard_state(model)
        if group is None or dist.get_world_size(group)==1:
            return
        params=dict(getattr(model,'_orig_mod',model).named_parameters())
        peak=torch.zeros(1,device=self.c.device)
        for name in d.drift_parameters:
            p=params[name]
            if id(p) in sharded:
                raise ValueError('Drift probe must name a TP-replicated parameter: '+name)
            value=local(p).detach().float()
            if value.numel():
                high,low=value.clone(),value.clone()
                dist.all_reduce(high,op=dist.ReduceOp.MAX,group=group)
                dist.all_reduce(low,op=dist.ReduceOp.MIN,group=group)
                peak=torch.maximum(peak,(high-low).abs().max().reshape(1))
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        self.state['weight_drift']=float(peak.cpu())
        if self.state['weight_drift']>d.drift_tolerance:
            self.pending_safety='replica_drift'

    def boundary(self,f):
        completed=f['step']+1
        signaled=self.c.sum(torch.tensor(int(self.signal_requested)))>0
        requests=None;error=None
        if self.c.rank==0:
            try:
                if bool(signaled):
                    submit(self.run,'save-stop',completed,request_id=f'signal-step-{completed}')
                safety=self.cfg.safety;reason=None
                if self.pending_safety:
                    reason=self.pending_safety
                if safety.max_wall_seconds and time.monotonic()-self.run_started>=safety.max_wall_seconds:
                    reason='wall_limit'
                if safety.disk_stop_bytes and shutil.disk_usage(self.run).free<safety.disk_stop_bytes:
                    reason='disk_reserve'
                if safety.heartbeat_path:
                    from .common import read
                    heartbeat=Path(safety.heartbeat_path)
                    if not heartbeat.exists() or time.time()-read(heartbeat)['time']>safety.heartbeat_timeout:
                        reason='controller_unhealthy'
                if reason:
                    submit(self.run,'save-stop',completed,request_id=f'{reason}-step-{completed}')
                    self.event('safety_stop_requested',reason=reason,step=completed)
                requests=self.control.pending(completed)
            except Exception as exc:
                error=f'control boundary: {type(exc).__name__}: {exc}'
        self.c.errors(error);requests=self.c.broadcast(requests)
        unsafe=self.c.broadcast(self.pending_safety if self.c.rank==0 else None)
        if unsafe:self.state['unsafe_reason']=unsafe
        if self.spike_abort:self.state['unsafe_reason']='configured_consecutive_spike_abort'
        checkpoint=self.cfg.checkpoint
        full=bool(checkpoint.full_every and completed%checkpoint.full_every==0)
        full|=checkpoint.final_full and completed==f['steps']
        full|=self.spike_abort or any(r['action'] in ('full','save-stop') for r in requests)
        weights=bool(checkpoint.weights_every and completed%checkpoint.weights_every==0)
        weights|=any(r['action']=='weights' for r in requests)
        result=None
        saving_started=time.perf_counter()
        # Diagnostic state is part of full resume, including pending pre-update probes.
        f['runtime_diagnostics']=self.diagnostic_state()
        if full:
            result=self.ck.save(f,completed,'full',self.state)
        if weights and (not full or not checkpoint.full_includes_weights):
            weight_result=self.ck.save(f,completed,'weights',self.state)
            if not full:
                result=weight_result
        checkpoint_seconds=time.perf_counter()-saving_started if full or weights else 0.
        if self.c.rank==0:
            for request in requests:
                self.control.ack(request,completed,status='complete',checkpoint=result)
        self.c.barrier()
        elapsed=time.perf_counter()-self.started
        sampler=f['sampler'].state_dict()
        details=dict(step=completed,updates=self.state['updates'],nan_skips=f['nan_skips'],
            spike_skips=f['spike_skips'],nonfinite_gradient_skips=self.state['nonfinite_gradient_skips'],
            norm=self.state['last_norm'],next_lrs=[g['lr'] for g in f['opt'].param_groups],sampler=sampler,
            used_lrs=self.used_lrs,samples=self.samples,branches=self.branches,
            loading_seconds=self.loading_seconds,diagnostics_seconds=self.diagnostic_seconds,
            checkpoint_seconds=checkpoint_seconds,
            compute_seconds=max(0.,elapsed-self.loading_seconds-self.diagnostic_seconds-checkpoint_seconds),
            attempt_seconds=elapsed,gradient_projection=self.state['gradient_projection'],
            projection_attempt=self.state['projection_attempt'],
            previous_projection_attempt=self.state.get('previous_projection_attempt'),
            adjacent_projection_cosine=self.state['adjacent_projection_cosine'])
        self.event('attempt',**details)
        if self.c.rank==0:
            write_json(self.run/'progress.json',dict(time=time.time(),**details),replace=True)
        if self.spike_abort:
            raise RuntimeError('Consecutive spike limit reached; completed full-state checkpoint acknowledged')
        stop=any(r['action']=='save-stop' for r in requests)
        if stop:
            self.event('graceful_stop',step=completed,checkpoint=result)
        return stop

