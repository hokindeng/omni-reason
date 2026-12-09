"""Trainium inference stages shared by the standalone runner and Platform."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent



def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temporary.replace(path)


def event(kind, **kwargs):
    print(json.dumps({'event': kind, 'time': time.time(), **kwargs}), flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_case(case, config=None):
    """Reject a request before any model loads; config is model_index.json."""
    from omni_reason.media_plan import WINDOW_KEYS, case_plan, check_capacity
    case_plan(case)
    if not isinstance(case.get('prompt'), str) or not case['prompt'].strip():
        raise ValueError('A nonempty instruction is required')
    if not case.get('sources'):
        raise ValueError('At least one source is required')
    frames = case['frames']
    if type(frames) is not int or frames < 1 or (frames-1) % 8:
        raise ValueError('Frames must be 8n+1')
    for name in ['height', 'width']:
        if type(case[name]) is not int or case[name] < 32 or case[name] % 32:
            raise ValueError('Dimensions must be positive multiples of 32')
    if case.get('steps', 50) < 2 or case.get('cfg', 1.5) < 0:
        raise ValueError('Invalid sampling configuration')
    for filename in case['sources']+case.get('references', []):
        if not Path(filename).is_file():
            raise FileNotFoundError(filename)
    check_capacity(frames, case['height'], case['width'], case['sources'], case.get('references', []),
                   config, **{name: case[name] for name in WINDOW_KEYS if name in case})


def make_cases(assets, work):
    from omni_reason.assets import resource
    examples = resource('examples.json')
    jobs = []
    for name, frames, suffix in [('robot',25,''), ('robot',25,'-repeat'), ('colorization',49,''), ('robot',49,''), ('robot',97,'')]:
        sample = examples[name]
        case = dict(id=f'{name}-{frames}{suffix}', prompt=sample['prompt'],
                    sources=[str(assets/x['path']) for x in sample['files'] if x['role']=='input'],
                    references=[str(assets/x['path']) for x in sample['files'] if x['role']=='reference'],
                    frames=frames, height=256, width=448, fps=24, seed=42, steps=50, cfg=1.5)
        validate_case(case)
        jobs.append(case)
    write_json(work/'cases.json', jobs)
    return jobs


def prepare(assets, work, ids):
    import gc
    import torch
    from transformers import GemmaTokenizerFast, Gemma3TextConfig, Gemma3TextModel
    from omni_reason.components import OmniReasonVAE, OmniReasonConnectors
    from omni_reason._vendor.reason.data.encode import GemmaTextEncoder, encode_media, patch_gemma_mask_value
    from omni_reason._vendor.reason.data.packing import AlignmentType, Condition, RoleType, build_example, collate
    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    cases = json.loads((work/'cases.json').read_text()) if (work/'cases.json').exists() else make_cases(assets, work)
    cases = [x for x in cases if not ids or x['id'] in ids]
    patch_gemma_mask_value()
    started = time.monotonic()
    # This Transformers version declares Gemma3Config on Gemma3TextModel.
    # Supply the released text-only config explicitly so cache and layer layout
    # both refer to the same 48-layer encoder, without multimodal defaults.
    text_config = Gemma3TextConfig.from_pretrained(str(assets/'text_encoder'), local_files_only=True)
    text = Gemma3TextModel.from_pretrained(str(assets/'text_encoder'), config=text_config,
        torch_dtype=torch.bfloat16, local_files_only=True).eval().requires_grad_(False)
    if len(text.layers) != text_config.num_hidden_layers:
        raise RuntimeError('Gemma text layer/config mismatch')
    tokenizer = GemmaTokenizerFast.from_pretrained(str(assets/'tokenizer'), local_files_only=True)
    connectors = OmniReasonConnectors.from_pretrained(str(assets/'connectors'), torch_dtype=torch.bfloat16, local_files_only=True).eval().requires_grad_(False)
    event('cpu_text_loaded', seconds=time.monotonic()-started, config_class=type(text.config).__name__,layers=len(text.layers))
    encoder = GemmaTextEncoder.__new__(GemmaTextEncoder)
    encoder.model, encoder.tokenizer, encoder.connector = text, tokenizer, connectors
    encoder.device, encoder.pad_id = torch.device('cpu'), tokenizer.pad_token_id or 0
    prompt_cache = {}
    with torch.inference_mode():
        for case in cases:
            if case['prompt'] not in prompt_cache:
                t0 = time.monotonic()
                encoded = encoder.encode(case['prompt'])
                prompt_cache[case['prompt']] = (encoded, time.monotonic()-t0)
                event('text_encoded', case=case['id'], seconds=prompt_cache[case['prompt']][1])
    del encoder, text
    gc.collect()
    vae = OmniReasonVAE.from_pretrained(str(assets/'vae'), torch_dtype=torch.bfloat16, local_files_only=True).eval().requires_grad_(False)
    config = json.loads((assets/'model_index.json').read_text())
    for case in cases:
        validate_case(case, config)
        out = work/'prepared'/case['id']
        if out.exists():
            raise FileExistsError(out)
        out.mkdir(parents=True)
        t0 = time.monotonic()
        conditions = []
        with torch.inference_mode():
            from omni_reason.media_plan import case_plan
            windows = case_plan(case)
            for paths, role, alignment, window in [
                    (case.get('references',[]), RoleType.REF, AlignmentType.UNALIGNED, windows['reference']),
                    (case['sources'], RoleType.SOURCE, AlignmentType.ALIGNED, windows['source'])]:
                for path in paths:
                    latent = encode_media(vae, path, window['num_frames'], [(case['height'],case['width'])],
                                          fps=case['fps'], start=window['start'])
                    conditions.append(Condition(latent, role=role, alignment=alignment))
            shape = ((case['frames']-1)//8+1, case['height']//32, case['width']//32)
            encoded, text_seconds = prompt_cache[case['prompt']]
            example = build_example(torch.zeros(128,*shape), conditions,
                text=encoded['video_prompt_embeds'].float(), text_mask=encoded['prompt_attention_mask'].float(),
                fps=case['fps'], null_ref=tuple(config.get('null_ref',(8,14))), pad_to=config.get('pad_to') or None,
                pad_to_buckets=config.get('pad_to_buckets',[1008,2704,3696]),
                ref_offset_sec=config.get('ref_offset_sec',2.), offset_step=config.get('offset_step',1.))
            batch = collate([example])
            batch.context, batch.context_mask = connectors.refine(batch.context, batch.context_mask)
            tensors = vars(batch)
            for key, value in tensors.items():
                if isinstance(value, torch.Tensor):
                    if not torch.isfinite(value).all():
                        raise ValueError('Nonfinite prepared tensor: '+key)
                    tensors[key] = value.detach().cpu()
            torch.save({'batch':tensors, 'shape':shape}, out/'batch.pt')
        write_json(out/'receipt.json', dict(case=case, text_seconds=text_seconds,
            media_and_connector_seconds=time.monotonic()-t0, batch_sha256=sha256(out/'batch.pt'),
            source_sha256={p:sha256(p) for p in case['sources']+case.get('references',[])}))
        event('prepared', case=case['id'], seconds=time.monotonic()-t0)


def sample(assets, work, ids, resident_control=None, command_source=None):
    import torch
    import torch_neuronx
    import torch.distributed as dist
    from omni_reason.components import OmniReasonTransformer, OmniReasonScheduler, OmniReasonVAE
    from omni_reason.parallel.mesh import init_dist
    from torch.distributed.device_mesh import init_device_mesh
    from omni_reason.neuron.topology import topology
    from omni_reason.parallel.tp import parallelize_videodit, load_weights_sharded
    from omni_reason.parallel.fsdp import compile_blocks
    from omni_reason.weights import transformer_weights, safe_open
    from omni_reason._vendor.reason.data.packing import PackedBatch
    from omni_reason._vendor.reason.inference.pipeline import generate, save_video
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    decode_threads=int(os.environ.get('OMNI_NEURON_DECODE_THREADS','6'))
    if not 1<=decode_threads<=12:
        raise ValueError('OMNI_NEURON_DECODE_THREADS must be between 1 and 12')
    rank = int(os.environ['RANK'])
    placement=topology()
    if int(os.environ['WORLD_SIZE']) != placement['ranks']:
        raise RuntimeError('Worker rank count differs from its explicit CFG topology')
    # The native backend assigns one physical logical core per torchrun rank.
    # Each worker then allocates on its current local device, as in training.
    init_dist(backend='neuron')
    device = torch.device('neuron')
    host_group = dist.new_group(backend='gloo')
    full_mesh=init_device_mesh('neuron',(placement['cfg'],placement['cp'],4),mesh_dim_names=('cfg','cp','tp'))
    mesh=full_mesh['tp'];cfg_mesh=full_mesh['cfg'];cp_mesh=full_mesh['cp']
    config = OmniReasonTransformer.load_config(str(assets/'transformer'))
    with torch.device('meta'):
        model = OmniReasonTransformer.from_config(config)
        parallelize_videodit(model, mesh)
    weights = transformer_weights(assets)
    with safe_open(weights) as checkpoint:
        missing = set(dict(model.named_parameters())) - set(checkpoint.keys())
        unexpected = set(checkpoint.keys()) - set(dict(model.named_parameters()))
        if missing or unexpected:
            raise RuntimeError(f'Checkpoint keys mismatch: missing={missing}, unexpected={unexpected}')
    t0 = time.monotonic()
    stats = load_weights_sharded(model, weights, mesh, device=device, dtype=torch.bfloat16)
    model.eval().requires_grad_(False)
    if any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):
        raise RuntimeError('Unmaterialized model tensors')
    torch._dynamo.config.recompile_limit=64
    compile_blocks(model)
    event('transformer_loaded', rank=rank, seconds=time.monotonic()-t0, stats=stats)
    scheduler = OmniReasonScheduler.from_pretrained(str(assets/'scheduler'), local_files_only=True)
    if resident_control is None:
        requests=[(None,work)]
    else:
        if rank==0:write_json(resident_control/'ready.json',{'ready':True,'pid':os.getpid(),'topology':placement})
        requests=command_source(resident_control,rank,dist,host_group)
    vae = None
    for request_number,work in requests:
      cases=json.loads((work/'cases.json').read_text())
      cases=[x for x in cases if not ids or x['id'] in ids]
      for case in cases:
        prepared = work/'prepared'/case['id']
        receipt = json.loads((prepared/'receipt.json').read_text())
        if sha256(prepared/'batch.pt') != receipt['batch_sha256'] or case != receipt['case']:
            raise RuntimeError('Prepared input identity changed')
        loaded = torch.load(prepared/'batch.pt', map_location='cpu', weights_only=True)
        batch = PackedBatch(**loaded['batch'])
        for name, value in vars(batch).items():
            if isinstance(value,torch.Tensor):
                setattr(batch,name,value.to(device=device,dtype=torch.bfloat16 if name in ('tokens','context') else value.dtype))
        out = work/'outputs'/case['id']
        if rank == 0:
            out.mkdir(parents=True, exist_ok=False)
        dist.barrier()
        event('generation_start',rank=rank,case=case['id'])
        dist.barrier(group=host_group)
        torch.neuron.synchronize()
        t0 = time.monotonic()
        with torch.inference_mode():
            from omni_reason.neuron.compute import RequestCompute
            if placement['cp']>1:
                from omni_reason.neuron.sequence_parallel import SequenceCompute, parallel_attention
                sampling_model=SequenceCompute(model,batch,cp_mesh,compact_time=True)
            elif os.environ.get('OMNI_NEURON_OPTIMIZATION','reuse')=='fast' and placement['cfg']==1:
                from omni_reason.neuron.prefix import PrefixRequestCompute
                sampling_model=PrefixRequestCompute(model,batch,compact_time=True)
            else:
                sampling_model=RequestCompute(model,batch,compact_time=True)
            if rank==0 and os.environ.get('OMNI_NEURON_PROGRESS','1')=='1':
                from omni_reason.neuron.progress import ReportingModel
                sampling_model=ReportingModel(sampling_model,work/'progress.json',case['steps'],
                    2 if placement['cfg']==1 and batch.context is not None and case['cfg']!=1 else 1,torch.neuron.synchronize)
            from omni_reason.neuron.cfg_parallel import parallel_cfg
            with ExitStack() as scope:
                if placement['cp']>1:scope.enter_context(parallel_attention(model,cp_mesh))
                if placement['cfg']==2:scope.enter_context(parallel_cfg(cfg_mesh))
                latent, _ = generate(sampling_model,None,batch,tuple(loaded['shape']),steps=case['steps'],
                                    cfg_scale=case['cfg'],seed=case['seed'],scheduler=scheduler)
            torch.neuron.synchronize()
            own_sampling_seconds=time.monotonic()-t0
            latent = latent.detach().cpu()
        rank_seconds=[None]*placement['ranks']
        dist.all_gather_object(rank_seconds,own_sampling_seconds,group=host_group)
        sampling_seconds=max(rank_seconds)
        if not torch.isfinite(latent).all():
            raise RuntimeError('Generated latent is not finite')
        hashes = [None]*placement['ranks']
        dist.all_gather_object(hashes, hashlib.sha256(latent.float().numpy().tobytes()).hexdigest(), group=host_group)
        if len(set(hashes)) != 1:
            raise RuntimeError('TP ranks produced different latents')
        if rank == 0:
            from omni_reason.neuron.progress import write_progress
            write_progress(work/'progress.json',{'phase':'decoding'})
            torch.save(latent,out/'latent.pt')
            t0 = time.monotonic()
            if vae is None:
                vae = OmniReasonVAE.from_pretrained(str(assets/'vae'),torch_dtype=torch.bfloat16,local_files_only=True).eval().requires_grad_(False)
            # TP host dispatch stays single-threaded. VAE runs on CPU after all
            # sampling completes and benefits from the separately measured pool.
            previous_threads=torch.get_num_threads()
            try:
                torch.set_num_threads(decode_threads)
                with torch.inference_mode():
                    pixels = vae.decode(latent)
            finally:
                torch.set_num_threads(previous_threads)
            if tuple(pixels.shape) != (1,3,case['frames'],case['height'],case['width']) or not torch.isfinite(pixels).all():
                raise RuntimeError('Invalid decoded output')
            video = save_video(pixels[0],out/'sample',fps=case['fps'],fmt='mp4')
            write_json(out/'receipt.json',dict(case=case,sampling_seconds=sampling_seconds,
                decode_and_save_seconds=time.monotonic()-t0,decode_threads=decode_threads,
                prepared=receipt,rank_latent_hashes=hashes,
                pixel_shape=list(pixels.shape),pixel_min=float(pixels.min()),pixel_max=float(pixels.max()),
                raw_pixel_sha256=hashlib.sha256(pixels.numpy().tobytes()).hexdigest(),
                output_sha256=sha256(video),torch_version=torch.__version__,device=str(device),
                topology=placement,rank_sampling_seconds=rank_seconds,
                timing_contract='accelerator-synchronized request compute setup and sampling; maximum rank',
                completed_at=time.time()))
            event('generation_complete',case=case['id'],sampling_seconds=sampling_seconds)
        dist.barrier()
      if resident_control is not None and rank==0:
        write_json(resident_control/'results'/f'{request_number:08d}.json',{'ok':True,'work':str(work)})
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['cases','prepare','sample'])
    parser.add_argument('--assets',type=Path,default=Path('/work/assets'))
    parser.add_argument('--work',type=Path,default=Path('/work'))
    parser.add_argument('--ids',nargs='*')
    args=parser.parse_args()
    if args.command=='cases': make_cases(args.assets,args.work)
    elif args.command=='prepare': prepare(args.assets,args.work,args.ids)
    elif args.command=='sample': sample(args.assets,args.work,args.ids)


if __name__=='__main__': main()
