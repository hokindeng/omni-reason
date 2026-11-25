"""Sampling-only TP/CFG/CP measurements using the installed Model implementation."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
import resource
from pathlib import Path
import time
from types import SimpleNamespace

def write(path,data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(path)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--prepared",type=Path,required=True)
    p.add_argument("--tp",type=int,default=4)
    p.add_argument("--cfg",type=int,choices=[1,2],default=2)
    p.add_argument("--cp",type=int,choices=[1,2,4,8],default=1)
    p.add_argument("--tiny",action="store_true")
    p.add_argument("--device",choices=["cpu","neuron"],default="neuron")
    p.add_argument("--cases",nargs="+",default=["robot-25"])
    p.add_argument("--modes",nargs="+",default=["sequential","parallel"])
    p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--sync-dir",type=Path)
    p.add_argument("--sync-parties",type=int,default=1)
    p.add_argument("--replica",type=int,default=0)
    p.add_argument("--baseline-output",type=Path,help="Verified prior TP4 output directory for independent concurrency controls")
    a=p.parse_args()
    import torch
    if a.device=="neuron":import torch_neuronx
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from omni_reason import OmniReasonTransformer,OmniReasonScheduler
    from omni_reason.parallel.mesh import init_dist
    from omni_reason.parallel.tp import parallelize_videodit,load_weights_sharded
    from omni_reason.parallel.fsdp import compile_blocks
    from omni_reason.weights import transformer_weights
    from omni_reason._vendor.reason.data.packing import PackedBatch
    from omni_reason._vendor.reason.model.transformer.patchify import patch_coords
    from omni_reason._vendor.reason.inference.pipeline import generate
    from omni_reason._vendor.reason.inference.sample import sample
    from omni_reason.neuron.compute import RequestCompute
    from omni_reason.neuron.cfg_parallel import parallel_cfg
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch._dynamo.config.recompile_limit=64
    assert int(os.environ["WORLD_SIZE"])==a.tp*a.cfg*a.cp
    rank=int(os.environ["RANK"])
    print(json.dumps({'event':'starting','rank':rank,'tp':a.tp,'cfg':a.cfg,'time':time.time()}),flush=True)
    init_dist(backend="neuron" if a.device=="neuron" else "gloo")
    host=dist.new_group(backend="gloo")
    mesh=init_device_mesh(a.device,(a.cfg,a.cp,a.tp),mesh_dim_names=("cfg","cp","tp"))
    tp_mesh=mesh["tp"];cfg_mesh=mesh["cfg"];cp_mesh=mesh['cp']
    if rank==0:a.output.mkdir(parents=True,exist_ok=False)
    dist.barrier(group=host)
    dtype=torch.bfloat16 if a.device=="neuron" else torch.float32
    sync=torch.neuron.synchronize if a.device=="neuron" else lambda:None
    if a.tiny:
        config=dict(dim=64,layers=2,heads=4,head_dim=16,in_channels=16,out_channels=16,
                    caption_dim=40,ada_layout="split",text_padding="tiled_registers")
        weights=a.output/"tiny.safetensors"
        if rank==0:
            from safetensors.torch import save_file
            torch.manual_seed(91)
            base=OmniReasonTransformer(**config).eval()
            with torch.no_grad():
                for parameter in base.parameters():parameter.normal_(std=.08)
            save_file(base.state_dict(),weights);del base
        dist.barrier(group=host)
    else:
        config=OmniReasonTransformer.load_config(str(a.assets/"transformer"))
        weights=transformer_weights(a.assets)
    with torch.device("meta"):
        model=OmniReasonTransformer.from_config(config)
        parallelize_videodit(model,tp_mesh)
    load_start=time.monotonic()
    stats=load_weights_sharded(model,weights,tp_mesh,device=a.device,dtype=dtype)
    print(json.dumps({'event':'weights_loaded','rank':rank,'seconds':time.monotonic()-load_start,'stats':stats}),flush=True)
    assert stats["zero_init"]==0,stats
    model.eval().requires_grad_(False)
    if a.device=="neuron":compile_blocks(model)
    scheduler=OmniReasonScheduler() if a.tiny else OmniReasonScheduler.from_pretrained(a.assets/"scheduler",local_files_only=True)
    report={"complete":False,"device":a.device,"tiny":a.tiny,"tp":a.tp,"cfg_replicas":a.cfg,
            "steps":5 if a.tiny else 50,"cp":a.cp,"cfg_gather_layout":os.environ.get("OMNI_CFG_GATHER_LAYOUT","paired"),"lnc_config":os.environ.get("NEURON_LOGICAL_NC_CONFIG"),"source_revision":"model-package-1.0.0","seed":a.seed,"replica":a.replica,"sync_parties":a.sync_parties,"rows":[],"weights_load":stats}
    if rank==0:write(a.output/"report.json",report)
    baselines={}
    baseline_report=None
    if a.baseline_output:
        assert not a.tiny and a.tp in (1,2,4,8,16,32) and a.cp in (1,2,4,8)
        baseline_report=json.loads((a.baseline_output/'report.json').read_text())
        assert baseline_report['complete'] and baseline_report['tp']==4 and baseline_report['cp']==1
        assert baseline_report.get('seed',42)==a.seed and baseline_report['steps']==50
        report['external_baseline']={'path':str(a.baseline_output),'report_sha256':hashlib.sha256((a.baseline_output/'report.json').read_bytes()).hexdigest()}
    report['comparison_scope']='external one-chip latent baseline' if a.baseline_output else 'same-layout first invocation (repeatability)'
    with torch.inference_mode():
      for case in (["text","no-text","cfg-one"] if a.tiny else (sorted(x.name for x in a.prepared.iterdir() if (x/'batch.pt').exists()) if a.cases==['all'] else a.cases)):
        if a.tiny:
            torch.manual_seed(11)
            batch=SimpleNamespace(positions=patch_coords(1,4,4,1),
                context=torch.randn(1,7,40) if case!="no-text" else None,
                context_mask=torch.tensor([[1,1,1,1,1,0,0]]) if case!="no-text" else None,
                denoise_mask=torch.tensor([[0.]*8+[1.]*8]),
                roles=torch.tensor([[0]*8+[1]*8]),role_position_ids=torch.zeros(1,16,dtype=torch.long),
                alignments=torch.zeros(1,16,dtype=torch.long),modality_ids=torch.zeros(1,16,dtype=torch.long))
            noise=torch.randn(1,16,16).to(device=a.device,dtype=dtype)
            mask=torch.ones(1,1,16,16,dtype=torch.bool);mask[:,:,:8,8:]=False
            mask=mask.to(a.device)
        else:
            root=a.prepared/case
            receipt=json.loads((root/"receipt.json").read_text())
            assert hashlib.sha256((root/"batch.pt").read_bytes()).hexdigest()==receipt["batch_sha256"]
            values=torch.load(root/"batch.pt",weights_only=True,map_location="cpu")
            batch=PackedBatch(**values["batch"]);shape=tuple(values["shape"])
        for k,v in vars(batch).items():
            if isinstance(v,torch.Tensor):
                setattr(batch,k,v.to(device=a.device,dtype=dtype if k in ("tokens","context") else v.dtype))
        if baseline_report is not None:
            previous=next(r for r in baseline_report['rows'] if r['case']==case and r['mode']=='sequential' and r['repeat']==0)
            reference=torch.load(a.baseline_output/f'{case}-sequential-0-latent.pt',weights_only=True,map_location='cpu').float()
            assert hashlib.sha256(reference.numpy().tobytes()).hexdigest()==previous['ranks'][0]['sha256']
            baselines[case]=reference
        for mode in a.modes:
          assert mode in ("sequential","parallel","cp-parallel")
          uses_cp=mode.startswith('cp')
          cfg_mode=mode.removeprefix('cp-') if '-' in mode else mode
          uses_cfg=cfg_mode in ('parallel','fused')
          assert not uses_cfg or a.cfg==2
          assert not uses_cp or a.cp>1
          for repeat in range(a.repeat):
            if a.sync_dir and repeat>0:
                if rank==0:
                    token=f'{case}-{repeat}'
                    ready=a.sync_dir/f'{token}-replica{a.replica}.json'
                    with ready.open('x') as f:json.dump({'ready':time.time()},f)
                    wait_until=time.monotonic()+600
                    while not all((a.sync_dir/f'{token}-replica{i}.json').exists() for i in range(a.sync_parties)):
                        assert time.monotonic()<wait_until,'Independent replica synchronization timed out'
                        time.sleep(.01)
                dist.barrier(group=host)
            dist.barrier(group=host);sync();started_at=time.time();start=time.monotonic()
            if uses_cp:
                from omni_reason.neuron.sequence_parallel import SequenceCompute,parallel_attention
                candidate=SequenceCompute(model,batch,cp_mesh,compact_time=True)
            else:candidate=RequestCompute(model,batch,compact_time=True)
            with ExitStack() as scope:
                if uses_cp:scope.enter_context(parallel_attention(model,cp_mesh))
                if uses_cfg:scope.enter_context(parallel_cfg(cfg_mesh,compile_device=a.device=="neuron",fused=cfg_mode=="fused"))
                if a.tiny:
                    result=sample(candidate,noise,batch.positions,batch.denoise_mask,steps=5,mask=mask,
                        context=batch.context,context_mask=batch.context_mask,
                        structural={k:getattr(batch,k) for k in ("roles","role_position_ids","alignments","modality_ids")},
                        cfg_scale=1.0 if case=="cfg-one" else 1.5,scheduler=scheduler)
                else:
                    result,_=generate(candidate,None,batch,shape,steps=50,cfg_scale=1.5,seed=a.seed,scheduler=scheduler)
            sync();seconds=time.monotonic()-start;finished_at=time.time()
            result=result.detach().float().cpu();assert torch.isfinite(result).all()
            if case not in baselines:baselines[case]=result.clone()
            difference=result-baselines[case]
            own={"rank":rank,"seconds":seconds,"started_at_epoch":started_at,"finished_at_epoch":finished_at,"sha256":hashlib.sha256(result.numpy().tobytes()).hexdigest(),
                'maxrss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
            if a.device=='neuron':
                for field in ['memory_allocated','memory_reserved','max_memory_allocated']:
                    fn=getattr(torch.neuron,field,None)
                    if fn:
                        try:own[field]=fn()
                        except Exception:pass
            all_ranks=[None]*dist.get_world_size();dist.all_gather_object(all_ranks,own,group=host)
            assert len({x["sha256"] for x in all_ranks})==1,all_ranks
            row={"case":case,"mode":mode,"repeat":repeat,"seconds_max":max(x["seconds"] for x in all_ranks),
                "mae":float(difference.abs().mean()),"max_error":float(difference.abs().max()),
                "exact":torch.equal(result,baselines[case]),"ranks":all_ranks}
            if a.tiny:assert row["max_error"]<(.02 if a.device=="neuron" else 1e-5),row
            if rank==0:
                torch.save(result,a.output/f"{case}-{mode}-{repeat}-latent.pt")
                report["rows"].append(row);write(a.output/"report.json",report);print(json.dumps(row),flush=True)
      if rank==0:
        report["complete"]=True;write(a.output/"report.json",report)
    dist.destroy_process_group()

if __name__=="__main__":main()
