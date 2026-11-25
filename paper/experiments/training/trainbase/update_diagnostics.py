"""Read-only, full-coordinate checks of actual AdamW steps."""
import math
import torch
from .diagnostics import local


def adam_prediction(geometry,optimizer,before):
    """Independent CPU reconstruction; never initialize or mutate optimizer state."""
    offsets={};offset=0
    for p,n in zip(geometry.params,geometry.sizes):
        offsets[id(p)]=(offset,n);offset+=n
    expected=before.clone();decay=torch.zeros_like(before)
    steps=[]
    for group in optimizer.param_groups:
        lr,wd,eps=group['lr'],group['weight_decay'],group['eps']
        b1,b2=group['betas']
        assert not group.get('amsgrad',False) and not group.get('maximize',False)
        for p in group['params']:
            if p.grad is None:continue
            offset,n=offsets[id(p)];s=optimizer.state.get(p,{})
            step=float(s['step'])+1 if 'step' in s else 1.
            steps.append(step)
            g=local(p.grad).detach().float().cpu().reshape(-1)
            m=local(s['exp_avg']).detach().float().cpu().reshape(-1).clone() if s else torch.zeros_like(g)
            v=local(s['exp_avg_sq']).detach().float().cpu().reshape(-1).clone() if s else torch.zeros_like(g)
            m.lerp_(g,1-b1);v.mul_(b2).addcmul_(g,g,value=1-b2)
            w=expected[offset:offset+n]
            w.mul_(1-lr*wd)
            decay[offset:offset+n].copy_(w-before[offset:offset+n])
            denom=v.sqrt().div_(math.sqrt(1-b2**step)).add_(eps)
            w.addcdiv_(m,denom,value=-lr/(1-b1**step))
    return expected,decay,sorted(set(steps))


def exact_update_metrics(geometry,gradient,delta,reduce_sum):
    values=reduce_sum(torch.tensor([geometry.dot(gradient,gradient),geometry.dot(delta,delta),
                                  geometry.dot(gradient,delta)],dtype=torch.float64))
    g2,d2,dot=map(float,values)
    if not all(math.isfinite(x) for x in (g2,d2,dot)):raise RuntimeError('Nonfinite exact update diagnostic')
    return dict(gradient_norm=math.sqrt(max(0,g2)),actual_delta_norm=math.sqrt(max(0,d2)),
                gradient_dot_delta=dot,descent_cosine=-dot/math.sqrt(g2*d2) if g2*d2 else None,
                exact_full_gradient=True,gradient_state='theta_before; after distributed sync; before clipping',
                delta_sign='theta_after - theta_before; negative dot predicts loss decrease')


def adam_audit_metrics(geometry,gradient,before,after,expected,decay,reduce_sum,*,device_update_rtol=None):
    delta=after-before;error=after-expected
    values=reduce_sum(torch.tensor([geometry.dot(error,error),geometry.dot(delta,delta),
        geometry.dot(gradient,decay),geometry.dot(decay,decay)],dtype=torch.float64))
    # Device and CPU FP32 kernels may differ by a few ULP. Compare the resulting
    # parameter values, not a cancellation-sensitive relative update error.
    # The pinned Neuron sqrt/div sequence has a measured maximum relative
    # update error of 3.30e-5 on signed log-spaced gradients 1e-14..1e1.
    # FP32 parameter ULPs alone are invalid near zero. Keep a separate 1e-4
    # allowance on the update, only for this device; CPU retains its old bound.
    if device_update_rtol is None:
        device_update_rtol=1e-4 if any(p.device.type=='neuron' for p in geometry.params) else 0.
    tolerance=(4*torch.finfo(torch.float32).eps*torch.maximum(before.abs(),expected.abs())+
               device_update_rtol*(expected-before).abs()+1e-12)
    bad=int((error.abs()>tolerance).sum())
    total_bad=int(reduce_sum(torch.tensor(bad)))
    relative=math.sqrt(float(values[0])/max(float(values[1]),1e-30))
    return dict(adam_rule_pass=total_bad==0 and math.isfinite(relative) and relative<=.001,coordinates_outside_tolerance=total_bad,device_update_rtol=device_update_rtol,
                parameter_error_norm=math.sqrt(max(0,float(values[0]))),
                relative_update_error=relative,
                weight_decay_dot_gradient=float(values[2]),weight_decay_norm=math.sqrt(max(0,float(values[3]))),
                tolerance='4*float32_eps*max(abs(theta_before),abs(expected_after))+device_update_rtol*abs(expected_delta)+1e-12')
