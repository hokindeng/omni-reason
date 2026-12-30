"""Encode user data, prepare a run, train, resume and export a component model."""
import argparse
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import time
from .engine.common import read, sha, write_json


def prepare_run(args):
    import yaml
    from .encoding import verify_encoded
    from .engine.entry import prepare
    from .settings import Config
    from .data.dataset import V1Dataset
    from omni_reason.weights import transformer_weights
    from omni_reason import assets as asset_tools
    assets, encoded, run = args.assets.resolve(), args.encoded.resolve(), args.run.resolve()
    if run.exists():
        raise FileExistsError('Choose a new run directory: '+str(run))
    data = verify_encoded(encoded)
    rows = asset_tools.model_files()
    if data['model_files']!={row['path']:row['sha256'] for row in rows}:
        raise ValueError('Encoding components differ from this model release')
    asset_tools.prepare_assets(assets,rows,asset_tools.resource('weights.json')['hf_runtime_commit'],offline=True)
    recipe = yaml.safe_load(args.config.read_text())
    runtime = recipe.pop('runtime')
    arch = read(assets/'transformer/config.json')
    model = {k:v for k,v in arch.items() if not k.startswith('_')}
    model['attention_backend']=model.pop('backend')
    model.update(text_refine='frozen_connector',text_refine_compile=False)
    recipe['model']=model
    recipe['vae']={'checkpoint_path':str(assets/'connectors/diffusion_pytorch_model.safetensors')}
    idx=read(assets/'model_index.json')
    recipe['data']=dict(data_root=str(encoded),train_manifest=str(encoded/'train.jsonl'),num_workers=0,
        num_frames=data['frames'],fps=data['fps'],resolution_buckets=[data['bucket']],
        null_ref=idx['null_ref'],pad_to=idx['pad_to'],pad_to_buckets=idx['pad_to_buckets'])
    recipe['position']=dict(ref_offset_sec=idx['ref_offset_sec'],offset_step=idx['offset_step'])
    if args.steps is not None:
        if args.steps<1:raise ValueError('--steps must be positive')
        recipe['training']['max_steps']=args.steps
    families={json.loads(line)['task_family'] for line in (encoded/'train.jsonl').read_text().splitlines()}
    if 'per_task_sample_weight' not in recipe['training']:
        recipe['training']['per_task_sample_weight']={name:1.0 for name in sorted(families)}
    runtime['empty_prompt']=str(encoded/data['empty_prompt'])
    run.mkdir(parents=True)
    (run/'train.yaml').write_text(yaml.safe_dump(recipe,sort_keys=False))
    write_json(run/'runtime.json',runtime)
    cfg=Config.from_yaml(run/'train.yaml')
    dataset=V1Dataset.from_config(cfg)
    for i in range(len(dataset)):
        dataset[i]  # Check real packing, text format and tensor shapes before renting compute.
    prepare(run,run/'train.yaml',run/'runtime.json',transformer_weights(assets))
    write_json(run/'resources.json',dict(assets=str(assets),encoded=str(encoded),encoding_sha256=sha(encoded/'encoding.json')))
    print(json.dumps(dict(status='prepared',run=str(run),samples=len(dataset),
        ranks=cfg.parallel.tp*cfg.parallel.sp*cfg.parallel.fsdp,
        global_batch=cfg.parallel.fsdp*cfg.training.batch_size*cfg.training.grad_accum,
        steps=cfg.training.max_steps),indent=2))


def train(args):
    from .encoding import verify_encoded
    from .settings import Config
    run=args.run.resolve()
    session=args.session or ('resume-' if args.command=='resume' else 'train-')+str(time.time_ns())
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',session):
        raise ValueError('Session names may contain letters, digits, underscores and hyphens (1–100 characters)')
    resources=read(run/'resources.json')
    if sha(Path(resources['encoded'])/'encoding.json')!=resources['encoding_sha256']:
        raise ValueError('Encoded data receipt changed after preparation')
    verify_encoded(resources['encoded'])
    from omni_reason import assets as asset_tools
    asset_tools.prepare_assets(Path(resources['assets']),asset_tools.model_files(),
        asset_tools.resource('weights.json')['hf_runtime_commit'],offline=True)
    cfg=Config.from_yaml(run/'train.yaml')
    ranks=cfg.parallel.tp*cfg.parallel.sp*cfg.parallel.fsdp
    if cfg.device=='neuron':
        import torch
        import torch_neuronx
        if not hasattr(torch,'neuron'):
            raise ValueError('This environment lacks native TorchNeuron; use the documented training environment')
    command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node',str(ranks),
        '--log-dir',str(run/'sessions'/session/'console'),'--redirects','3','--tee','0:3',
        '-m','omni_reason_training.worker','--run',str(run),'--session',session]
    if args.command=='resume':command+=['--checkpoint',str(args.checkpoint.resolve())]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if cfg.device=='neuron':
        env.setdefault('NEURON_LOGICAL_NC_CONFIG','2')
        env.setdefault('TORCH_NEURONX_NEFF_CACHE_DIR',str(run.parent/'neuron-cache'))
    raise SystemExit(subprocess.call(command,env=env))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    p=commands.add_parser('example',help='Create a tiny original video training dataset')
    p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('encode',help='Encode target/source videos and instructions')
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--frames',type=int,default=25)
    p.add_argument('--bucket',nargs=2,type=int,default=[256,448],metavar=('H','W'))
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto',
                   help='auto (default) uses a CUDA GPU when present and the host CPU otherwise, including on Trainium')
    p=commands.add_parser('prepare',help='Verify inputs and bind a training configuration')
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--encoded',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--steps',type=int)
    for verb in ('train','resume'):
        p=commands.add_parser(verb,help='Launch distributed training' if verb=='train' else 'Continue a complete checkpoint')
        p.add_argument('--run',type=Path,required=True);p.add_argument('--session')
        if verb=='resume':p.add_argument('--checkpoint',type=Path,required=True)
    p=commands.add_parser('stop',help='Save complete state at an update boundary, then stop')
    p.add_argument('--run',type=Path,required=True);p.add_argument('--at',type=int)
    p=commands.add_parser('export',help='Export consolidated weights as a component model')
    p.add_argument('--run',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--link-frozen',action='store_true',help='Reuse frozen component files locally; not a portable bundle')
    args=parser.parse_args(argv)
    try:
        if args.command=='example':
            from .encoding import example
            example(args.output)
        elif args.command=='encode':
            from .encoding import encode
            encode(args.manifest,args.assets,args.output,args.frames,args.bucket,args.device)
        elif args.command=='prepare':prepare_run(args)
        elif args.command in ('train','resume'):train(args)
        elif args.command=='stop':
            from .engine.control import submit
            print(json.dumps(submit(args.run,'save-stop',args.at,None)),flush=True)
        elif args.command=='export':
            from .exporting import export
            export(args.run,args.checkpoint,args.output,args.link_frozen)
    except (ValueError,OSError) as exc:
        parser.exit(2,f'Training command failed: {exc}\n')
