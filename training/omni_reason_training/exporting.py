"""Export a complete saved update to the shared inference component format."""
from pathlib import Path
import os
import shutil
from .engine.common import read,sha,write_json


def export(run,checkpoint,output,link_frozen=False):
    import torch
    from safetensors import safe_open
    from omni_reason import OmniReasonTransformer
    from omni_reason.notices import install as install_notices
    run,checkpoint,output=map(lambda p:Path(p).resolve(),(run,checkpoint,output))
    receipt=read(checkpoint/'complete.json')
    if receipt.get('kind')!='full' or not receipt.get('resume_allowed',True) or not receipt.get('weights'):
        raise ValueError('Export requires a complete checkpoint with consolidated weights')
    if receipt['binding']['bundle_sha256']!=sha(run/'bundle.json'):
        raise ValueError('Checkpoint belongs to another training run')
    weight=receipt['weights']
    source=run/'weights'/f"step-{receipt['step']:09d}"/weight['file']
    if source.stat().st_size!=weight['bytes'] or sha(source)!=weight['sha256']:
        raise ValueError('Consolidated weights differ from their checkpoint receipt')
    assets=Path(read(run/'resources.json')['assets'])
    config=read(assets/'transformer/config.json')
    with torch.device('meta'):
        expected=OmniReasonTransformer(**{k:v for k,v in config.items() if not k.startswith('_')}).state_dict()
    with safe_open(source,framework='pt',device='cpu') as tensors:
        if set(tensors.keys())!=set(expected):
            raise ValueError('Exported transformer keys do not match the inference architecture')
        for name,value in expected.items():
            if tuple(tensors.get_slice(name).get_shape())!=tuple(value.shape):
                raise ValueError('Exported transformer shape differs: '+name)
    output.mkdir(parents=True,exist_ok=False)
    files={}
    for folder in ('transformer','vae','text_encoder','tokenizer','connectors','scheduler'):
        (output/folder).mkdir()
        for path in sorted((assets/folder).iterdir()):
            if not path.is_file() or path.name.startswith('.'):
                continue
            if folder=='transformer' and path.name!='config.json':
                continue
            dest=output/folder/path.name
            origin=path
            if link_frozen and origin!=source:
                dest.symlink_to(origin)
            else:
                shutil.copyfile(origin,dest)
            files[dest.relative_to(output).as_posix()]=dict(bytes=dest.stat().st_size,sha256=sha(dest))
    dest=output/'transformer/diffusion_pytorch_model.safetensors'
    shutil.copyfile(source,dest)
    files['transformer/'+dest.name]=dict(bytes=dest.stat().st_size,sha256=sha(dest))
    shutil.copyfile(assets/'model_index.json',output/'model_index.json')
    files['model_index.json']=dict(bytes=(output/'model_index.json').stat().st_size,sha256=sha(output/'model_index.json'))
    notices=install_notices(output)
    write_json(output/'export.json',dict(schema='omni-reason-trained-model-v1',step=receipt['step'],
        updates=receipt['updates'],portable=not link_frozen,files=files,notices=notices,
        modification='Transformer fine-tuned by this training run; upstream component terms retained.',
        checkpoint_sha256=sha(checkpoint/'complete.json')))
    print('Exported component model:',output,flush=True)
    return output
