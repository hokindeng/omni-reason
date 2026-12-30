"""Encode user-owned source/target videos with the released frozen components."""
from pathlib import Path
import json
import math
from .engine.common import read, sha, write_json


def raw_rows(manifest):
    manifest = Path(manifest).resolve()
    rows, ids = [], set()
    for number, line in enumerate(manifest.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip() for k in ('id','target','prompt','task_family')):
            raise ValueError(f'Row {number}: id, target, prompt and task_family must be nonempty strings')
        if row['id'] in ids:
            raise ValueError('Repeated sample id: '+row['id'])
        ids.add(row['id'])
        for key in ('sources','references'):
            paths = row.get(key, [])
            if not isinstance(paths, list) or not all(isinstance(p, str) and p for p in paths):
                raise ValueError(f'Row {number}: {key} must be a list of media paths')
            row[key] = [str((manifest.parent/p).resolve()) for p in paths]
        if not row['sources']:
            raise ValueError(f'Row {number}: at least one source is required')
        row['target'] = str((manifest.parent/row['target']).resolve())
        for path in [row['target'], *row['sources'], *row['references']]:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        rows.append(row)
    if not rows:
        raise ValueError('The raw manifest has no samples')
    return rows


def encode(manifest, assets, output, frames=25, bucket=(256,448), device='auto'):
    import torch
    from transformers import Gemma3TextConfig, Gemma3TextModel, GemmaTokenizerFast
    from omni_reason import OmniReasonConnectors, OmniReasonVAE
    from omni_reason._vendor.reason.data.encode import GemmaTextEncoder, encode_media, patch_gemma_mask_value
    from omni_reason import assets as asset_tools

    if frames < 1 or (frames-1)%8 or len(bucket)!=2 or min(bucket)<32 or any(v%32 for v in bucket):
        raise ValueError('Frames must be 8n+1; height/width must be multiples of 32')
    if device=='auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device not in ('cpu','cuda') or device=='cuda' and not torch.cuda.is_available():
        raise ValueError('Choose an available encoding device: cpu or cuda')
    print('Encoding device:',device,flush=True)
    rows = raw_rows(manifest)
    assets, output = Path(assets).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    release = asset_tools.resource('weights.json')
    asset_tools.prepare_assets(assets, asset_tools.model_files(), release['hf_runtime_commit'], offline=True)
    output.mkdir(parents=True)
    (output/'latents').mkdir(); (output/'text').mkdir()
    dtype = torch.bfloat16
    patch_gemma_mask_value()
    connectors = OmniReasonConnectors.from_pretrained(assets/'connectors', torch_dtype=dtype).eval().requires_grad_(False)
    # Supply the text-only config explicitly, as inference does: otherwise the
    # cache layout can differ from the released 48-layer encoder.
    text_config = Gemma3TextConfig.from_pretrained(assets/'text_encoder', local_files_only=True)
    text_model = Gemma3TextModel.from_pretrained(assets/'text_encoder', config=text_config, torch_dtype=dtype, local_files_only=True).to(device).eval().requires_grad_(False)
    text = GemmaTextEncoder.__new__(GemmaTextEncoder)
    text.model, text.connector, text.device = text_model, connectors, torch.device(device)
    text.tokenizer = GemmaTokenizerFast.from_pretrained(assets/'tokenizer', local_files_only=True)
    text.pad_id = text.tokenizer.pad_token_id or 0
    conditions = {}
    with torch.inference_mode():
        # Include the actual empty instruction for classifier-free conditioning.
        for prompt in dict.fromkeys([''] + [row['prompt'] for row in rows]):
            name = f'text/{len(conditions):06d}.pt'
            encoded = text.encode(prompt)
            torch.save({k:v.cpu() if isinstance(v,torch.Tensor) else v for k,v in encoded.items()}, output/name)
            conditions[prompt] = name
            print('Encoded instruction',len(conditions),flush=True)
    del text, text_model, connectors
    import gc
    gc.collect()
    if device=='cuda':
        torch.cuda.empty_cache()
    vae = OmniReasonVAE.from_pretrained(assets/'vae', torch_dtype=dtype).to(device).eval().requires_grad_(False)
    media, source_hashes = {}, {}
    fps = read(assets/'model_index.json')['fps']
    with torch.inference_mode():
        for row in rows:
            for path in [row['target'], *row['sources'], *row['references']]:
                if path not in media:
                    before = sha(path)
                    latent = encode_media(vae,path,frames,[tuple(bucket)],fps=fps).float().cpu()
                    if not torch.isfinite(latent).all():
                        raise ValueError('Nonfinite encoded latent: '+path)
                    if sha(path)!=before:
                        raise ValueError('Input changed during encoding: '+path)
                    name = f'latents/{len(media):06d}.pt'
                    torch.save(latent,output/name)
                    media[path], source_hashes[path] = name, before
                    print('Encoded media',len(media),flush=True)
    result = [dict(id=row['id'],task_family=row['task_family'],caption=row['prompt'],
                   video_path=media[row['target']],text_path=conditions[row['prompt']],
                   sources=[dict(path=media[p],alignment='aligned') for p in row['sources']],
                   refs=[dict(path=media[p],alignment='unaligned') for p in row['references']]) for row in rows]
    (output/'train.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in result))
    files = {p.relative_to(output).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
             for p in sorted(output.rglob('*')) if p.is_file()}
    write_json(output/'encoding.json',dict(schema='omni-reason-encoded-v1',rows=len(result),
        frames=frames,bucket=list(bucket),fps=fps,text_format='extractor',empty_prompt=conditions[''],
        raw_manifest_sha256=sha(manifest),raw_media=source_hashes,files=files,
        model_files={row['path']:row['sha256'] for row in asset_tools.model_files()}))
    print('Encoded dataset:',output,flush=True)
    return output


def verify_encoded(root):
    root = Path(root).resolve()
    receipt = read(root/'encoding.json')
    if receipt.get('schema')!='omni-reason-encoded-v1' or receipt.get('text_format')!='extractor':
        raise ValueError('Use a dataset produced by this encoder')
    for name, item in receipt['files'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:
            raise ValueError('Encoded dataset changed: '+name)
    return receipt


def example(output):
    """Create original, tiny motion/segmentation pairs; no dataset access needed."""
    import av
    import numpy as np
    from PIL import Image, ImageDraw
    output = Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for index in range(8):
        clips=[[],[]]
        for frame in range(25):
            x=40+(frame*6+index*13)%300
            for mask in (False,True):
                im=Image.new('RGB',(448,256),(0,0,0) if mask else (35,42,55))
                draw=ImageDraw.Draw(im)
                draw.ellipse((x,70,x+48,118),fill=(255,255,255) if mask else (235,65,55))
                if not mask:
                    draw.rectangle((310,160,365,215),fill=(40,100,225))
                clips[int(mask)].append(np.asarray(im))
        names=[]
        for kind,clip in zip(('source','target'),clips):
            name=f'{index:02d}-{kind}.mp4';names.append(name)
            with av.open(str(output/name),'w') as container:
                stream=container.add_stream('libx264',rate=24)
                stream.width,stream.height,stream.pix_fmt=448,256,'yuv420p'
                stream.options={'crf':'12'}
                for pixels in clip:
                    for packet in stream.encode(av.VideoFrame.from_ndarray(pixels,format='rgb24')):
                        container.mux(packet)
                for packet in stream.encode():container.mux(packet)
        for repeat in range(4):
            rows.append(dict(id=f'circle-{index}-{repeat}',task_family='circle-segmentation',
                sources=[names[0]],target=names[1],references=[],
                prompt='Output a binary segmentation video of the moving red circle. Render the circle white and everything else black.'))
    path=output/'train.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    print(path)
    return path
