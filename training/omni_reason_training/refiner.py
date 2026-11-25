"""Load only the frozen video connector used by the original training loop."""
from pathlib import Path
import json
import torch
from safetensors import safe_open
from omni_reason._vendor.reason.model.text_refine import TextRefiner
from omni_reason._vendor.ltx.text_encoders.gemma.encoders.encoder_configurator import EmbeddingsProcessorConfigurator


def build_text_refiner(mode, checkpoint_path, device, dtype=None, *, compile=False):
    if mode == 'none':
        return None
    if mode != 'frozen_connector':
        raise ValueError('Unsupported text refinement: '+str(mode))
    path = Path(checkpoint_path)
    architecture = json.loads(path.with_name('config.json').read_text())['architecture']
    dtype = dtype or torch.bfloat16
    with torch.device('meta'):
        processor = EmbeddingsProcessorConfigurator.from_config({'transformer': architecture})
    connector = processor.video_connector
    del processor
    connector.to_empty(device='cpu')
    connector.to(dtype=dtype)
    prefix = 'processor.video_connector.'
    with safe_open(path, framework='pt', device='cpu') as tensors:
        state = {key[len(prefix):]: tensors.get_tensor(key)
                 for key in tensors.keys() if key.startswith(prefix)}
    connector.load_state_dict(state, strict=True)
    connector.to(device).eval().requires_grad_(False)
    refiner = TextRefiner.__new__(TextRefiner)
    refiner._connector = torch.compile(connector, backend='neuron', dynamic=False) if compile and device == 'neuron' else connector
    refiner.device, refiner.dtype, refiner.processor = torch.device(device), dtype, None
    return refiner
