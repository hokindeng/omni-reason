"""Extend the horizon at the exact endpoint LR while preserving all learned state."""
import copy,math,runpy
from pathlib import Path
W=Path('__OMNI_A10K_LOCATION_005__')
# Reuse the established recursive tensor/state hashing, adding only max_steps
# to the explicit configuration fields allowed to change for this continuation.
source=(W/'scripts/2026-10-16_state-transform.py').read_text()
source=source.replace("('cfg', 'ckpt_dir'),","('cfg', 'ckpt_dir'), ('cfg', 'max_steps'),")
scope={};exec(compile(source,'existing-state-digest-with-horizon','exec'),scope)
protected_digest=scope['protected_digest']
def transform(ck,parent_binding,new_binding,parent_cfg,new_cfg):
 assert ck['binding']==parent_binding and new_binding!=parent_binding and ck['cfg']==parent_cfg
 endpoint=parent_cfg['lr']*(13/17)
 assert new_cfg==dict(parent_cfg,lr=endpoint,max_steps=10000,ckpt_dir=new_cfg['ckpt_dir'])
 assert ck['step']==4000 and 0<ck['runtime']['updates']<=4000
 assert ck['nan_skips']==ck['runtime']['nonfinite_gradient_skips']==0
 assert ck['sampler']==dict(seed=48,epoch=1,cursor=0,num_samples=128000,world_size=16)
 before=protected_digest(ck)
 result=dict(ck,binding=dict(new_binding),cfg=dict(new_cfg),opt=dict(ck['opt'],param_groups=copy.deepcopy(ck['opt']['param_groups'])),sched=copy.deepcopy(ck['sched']))
 for group in result['opt']['param_groups']:
  assert math.isclose(group['lr'],endpoint,rel_tol=1e-12,abs_tol=1e-20)
  group['initial_lr']=endpoint
 result['sched']['base_lrs']=[endpoint for _ in result['sched']['base_lrs']]
 assert result['sched']['last_epoch']==ck['sched']['last_epoch']
 assert result['sched']['_last_lr']==ck['sched']['_last_lr']
 assert {float(s['step']) for s in result['opt']['state'].values() if 'step' in s}=={float(ck['runtime']['updates'])}
 assert protected_digest(result)==before
 return result,before
