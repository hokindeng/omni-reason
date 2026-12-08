"""Lazy Trainium entry for the shared model CLI; no device imports on CUDA/CPU."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from .topology import chip_ids,topology


def validate(args):
    ids=chip_ids(args.chip_ids)
    if len(ids)>2 and not args.advanced_cp:
        raise ValueError('4/8/16 chips use CP; explicitly choose --advanced-cp after reading its output-fidelity results')
    if args.resident:
        raise ValueError('--resident selects a CUDA mode; the Trainium engine is always resident')
    if args.optimization not in ('reuse','fast'):
        raise ValueError('Trainium supports --optimization reuse (default) or fast')
    if args.optimization=='fast' and len(ids)>1:
        raise ValueError('--optimization fast is single-chip only (CFG runs sequentially there)')
    if args.checkpoint:
        raise ValueError('Trainium currently accepts the verified released component model; use CUDA for custom training exports')
    if not 1<=args.decode_threads<=12:raise ValueError('--decode-threads must be between 1 and 12')
    return ids


def doctor(args):
    ids=chip_ids(args.chip_ids)
    checks={'linux':sys.platform=='linux','assigned_devices':all(Path(f'/dev/neuron{i}').is_char_device() for i in ids),
            'torch_neuronx':importlib.util.find_spec('torch_neuronx') is not None,
            'parallel_helpers':importlib.util.find_spec('omni_reason.parallel') is not None,
            'ffmpeg':shutil.which('ffmpeg') is not None}
    return {'status':'PASS' if all(checks.values()) else 'FAIL','backend':'trainium','checks':checks,
            'chip_ids':ids,'topology':topology({'OMNI_NEURON_CHIPS':str(len(ids))})}


def generate(args,paths,prompt,sources,references):
    from .engine import Engine
    ids=validate(args)
    location=paths['model_index.json'].parent
    resolve=lambda names:[str(paths[name] if name in paths else Path(name).resolve()) for name in names]
    case={'id':'task','prompt':prompt,'sources':resolve(sources),'references':resolve(references),
          'frames':args.frames,'height':args.bucket[0],'width':args.bucket[1],
          'fps':24,'seed':args.seed,'steps':args.steps,'cfg':args.cfg_scale}
    from omni_reason.cli import window_options
    case.update(window_options(args))
    args.output.mkdir(parents=True,exist_ok=False)
    with Engine(location,args.output/'runtime',chips=args.chip_ids,
                decode_threads=args.decode_threads,cache=args.cache_dir,
                optimization=args.optimization) as engine:
        result=engine.run(case,on_progress=lambda v:print(json.dumps(v),flush=True))
    video=args.output/'sample_000.mp4';shutil.copy2(result['result'],video)
    receipt=args.output/'inference-receipt.json';shutil.copy2(result['receipt'],receipt)
    config=args.output/'inference-config.json'
    config.write_text(json.dumps(dict(case,backend='trainium',chip_ids=ids,
        topology=topology({'OMNI_NEURON_CHIPS':str(len(ids))}),assets=str(location),
        dtype='bfloat16',sampling_state_dtype='float32',decode_threads=args.decode_threads,
        optimization=args.optimization,
        compute_setup_and_sampling=True),indent=2)+'\n')
    return [str(video)],config

