from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT/'vendor/h/source/omni-reason'
OPTIMIZED = ROOT/'vendor/optimized'


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*2**20), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value, *, replace=False):
    """Publish only fully flushed JSON; immutable records cannot be overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f'.tmp-{os.getpid()}')
    with temp.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    if replace:
        os.replace(temp, path)
    else:
        # Link is an atomic create-if-absent operation on the shared local disk.
        os.link(temp, path)
        temp.unlink()


def bootstrap():
    sys.path[:0] = [str(CORE), str(OPTIMIZED),
                    str(ROOT/'vendor/h/ltx-code/packages/ltx-core/src'),
                    str(ROOT/'vendor/h/ltx-code/packages/ltx-trainer/src'),
                    str(ROOT/'vendor/h/vae-pkg')]
    os.environ['CACHE_R6_BASE'] = str(OPTIMIZED/'connector_object_cache.py')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def verify_sources():
    pins = read(ROOT/'provenance/source-pins.json')
    for name, record in pins.items():
        path = ROOT/name
        if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
            raise ValueError('Pinned source changed: '+name)
    return len(pins)


def code_identity():
    paths = sorted((ROOT/'trainbase').glob('*.py'))
    return {p.relative_to(ROOT).as_posix():sha(p) for p in paths}

