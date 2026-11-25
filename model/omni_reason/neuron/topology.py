"""Validated Trainium2 chip layouts and a shared per-host allocation lease."""
import os
from pathlib import Path
import re


def chip_ids(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d+(,\d+)*', value):
        raise ValueError('Use explicit comma-separated Trainium2 chip IDs')
    ids = [int(x) for x in value.split(',')]
    count = len(ids)
    if count not in (1, 2, 4, 8, 16):
        raise ValueError('Supported chip counts: 1, 2, 4, 8, 16')
    if ids != list(range(ids[0], ids[0] + count)) or ids[0] % count or ids[-1] > 15:
        raise ValueError('Use distinct, consecutive, aligned chips within 0..15')
    return ids


def topology(environ=None):
    env = os.environ if environ is None else environ
    value = env.get('OMNI_NEURON_CHIPS', '1')
    if value not in ('1', '2', '4', '8', '16'):
        raise ValueError('OMNI_NEURON_CHIPS must be 1, 2, 4, 8 or 16')
    count = int(value)
    return {'tp': 4, 'cfg': 1 if count == 1 else 2,
            'cp': 1 if count <= 2 else count // 2, 'ranks': count * 4, 'chips': count}


def environment(ids, decode_threads=6, cache=None, base=None):
    ids = chip_ids(','.join(map(str, ids)))
    if type(decode_threads) is not int or not 1 <= decode_threads <= 12:
        raise ValueError('Decode threads must be between 1 and 12')
    env = dict(os.environ if base is None else base)
    cores = f'{ids[0]*4}-{ids[-1]*4+3}'
    if env.get('NEURON_RT_VISIBLE_CORES', cores) != cores:
        raise ValueError('Requested chips differ from NEURON_RT_VISIBLE_CORES')
    if env.get('NEURON_LOGICAL_NC_CONFIG', '2') != '2':
        raise ValueError('This build requires NEURON_LOGICAL_NC_CONFIG=2')
    env.update(NEURON_LOGICAL_NC_CONFIG='2', NEURON_RT_VISIBLE_CORES=cores,
               OMNI_NEURON_CHIPS=str(len(ids)), OMNI_NEURON_DECODE_THREADS=str(decode_threads),
               OMNI_CFG_GATHER_LAYOUT='global' if len(ids)>2 else 'paired',
               OMNI_REASON_PG_TIMEOUT_S='14400', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TORCH_NEURONX_FALLBACK_ONLY_FOR_UNIMPLEMENTED_OPS='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    if cache:
        root=Path(cache).resolve();root.mkdir(parents=True,exist_ok=True)
        for name in ('compiler','local'):(root/name).mkdir(exist_ok=True)
        env['TORCH_NEURONX_NEFF_CACHE_DIR']=str(root/'compiler')
        env['TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR']=str(root/'local')
    return env


class ChipLease:
    """Cooperative process locks; containers must mount the same host lock directory."""
    def __init__(self, ids, directory=None):
        self.ids = chip_ids(','.join(map(str, ids)))
        self.directory=Path(directory or os.environ.get('OMNI_NEURON_LOCK_DIR', f'/tmp/omni-neuron-{os.getuid()}'))
        self.handles=[]

    def acquire(self):
        import fcntl
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            for chip in self.ids:
                handle=(self.directory/f'chip-{chip}.lock').open('a')
                self.handles.append(handle)
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            self.close()
            raise RuntimeError('An assigned Trainium chip is already leased or unavailable') from exc
        return self

    def close(self):
        for handle in reversed(self.handles):handle.close()
        self.handles=[]

    def __enter__(self):return self.acquire()
    def __exit__(self,*_):self.close()
