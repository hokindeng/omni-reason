"""Download and verify the pinned component model and included examples."""
import hashlib
import errno
import json
import os
from pathlib import Path, PurePosixPath
import re

RESOURCES = Path(__file__).resolve().parent / 'resources'


def resource(name):
    return json.loads((RESOURCES / name).read_text(encoding='utf-8'))


def within(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in name:
        raise ValueError(f'Unsafe asset path: {name}')
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Asset escapes its directory: {name}')
    return path


def model_files():
    prefix = 'releases/v1.0.0/models/omni-reason-1/'
    rows = []
    for item in resource('assets.json')['files']:
        if item.get('role') == 'notice':
            continue
        key = item['source']['key']
        if not key.startswith(prefix):
            raise ValueError('Model asset is outside the versioned mirror')
        rows.append({**item, 'path': key[len(prefix):]})
    return rows


def signature(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def verify(path, item, cache, remedy='Delete {path} and rerun to download the pinned file.'):
    before = signature(path)
    if before[2] != item['bytes']:
        raise ValueError(f'Size mismatch: {path}. ' + remedy.format(path=path))
    entry = {'signature': before, 'sha256': item['sha256']}
    if cache.get(str(path)) == entry:
        return
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    if signature(path) != before or digest.hexdigest() != item['sha256']:
        raise ValueError(f'SHA-256 mismatch: {path}. ' + remedy.format(path=path))
    cache[str(path)] = entry


def download_file(name, root, revision):
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ValueError('Install model/cuda-requirements.txt in this Python environment.') from exc
    if not re.fullmatch(r'[0-9a-f]{40}', revision or ''):
        raise ValueError('The asset manifest must pin an exact HF revision.')
    repository = resource('weights.json')['hf_repository']
    try:
        hf_hub_download(repository, name, revision=revision, local_dir=str(root))
    except Exception as exc:
        raise ValueError('HF download failed (' + type(exc).__name__ + '). Check network, '
                         'disk space and access to ' + repository + '; retry the command. '
                         'For restricted access, sign in with `hf auth login` first. '
                         'Details: ' + str(exc)) from exc


MISSING_HINT = ('Prepare the model with `python model/run.py --download-only --assets DIR` '
                'or copy it from the S3 mirror described in model/README.md.')


def prepare_assets(root, rows, revision, offline=False, *, verification_cache=None,
                   missing_hint=MISSING_HINT):
    from .notices import install
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    install(root)
    cache_path = Path(verification_cache) if verification_cache else root / '.omni-verified.json'
    if verification_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        cache = json.loads(cache_path.read_text())
        if not isinstance(cache, dict):
            cache = {}
    except (OSError, ValueError):
        cache = {}
    resolved = {}
    for i, item in enumerate(rows, 1):
        path = within(root, item['path'])
        if not path.exists():
            if offline:
                raise ValueError(f'Missing local asset: {item["path"]}. {missing_hint}')
            print(f'[{i}/{len(rows)}] Download {item["path"]}', flush=True)
            download_file(item['path'], root, revision)
        print(f'[{i}/{len(rows)}] Verify {item["path"]}', flush=True)
        verify(path, item, cache)
        resolved[item['path']] = path
        temporary = cache_path.with_name(f'{cache_path.name}.{os.getpid()}.tmp')
        try:
            temporary.write_text(json.dumps(cache))
            temporary.replace(cache_path)
        except OSError as exc:
            # Verification is authoritative; this optional acceleration cache
            # need not be writable when a worker mounts immutable shared assets.
            if exc.errno not in (errno.EROFS, errno.EACCES):
                raise
    return resolved


def trained_model_files(root):
    """Validate a training export without substituting published model weights."""
    root = root.resolve()
    receipt = json.loads((root / 'export.json').read_text())
    if receipt.get('schema') != 'omni-reason-trained-model-v1':
        raise ValueError('Unsupported training export; export a complete checkpoint first.')
    frozen = {x['path']: x for x in model_files()
              if not x['path'].startswith('transformer/') or x['path'] == 'transformer/config.json'}
    weight = 'transformer/diffusion_pytorch_model.safetensors'
    files = receipt.get('files', {})
    if set(files) != set(frozen) | {weight}:
        raise ValueError('Training export has missing or unexpected components.')
    if (root / 'transformer/diffusion_pytorch_model.safetensors.index.json').exists():
        raise ValueError('Training export contains a stale transformer shard index.')
    resolved, cache = {}, {}
    for name, item in files.items():
        if not isinstance(item, dict) or type(item.get('bytes')) is not int or item['bytes'] < 1 \
                or not re.fullmatch(r'[0-9a-f]{64}', item.get('sha256', '')):
            raise ValueError('Invalid export file receipt: ' + name)
        if name in frozen and any(item[k] != frozen[name][k] for k in ('bytes', 'sha256')):
            raise ValueError('Frozen component differs from the supported release: ' + name)
        # Local exports may explicitly link immutable frozen components to an
        # existing installation. Their bytes must still match the release pins.
        path = root / name
        if name == weight or receipt.get('portable', True):
            path = within(root, name)
        verify(path, item, cache, 'Export the checkpoint again with training/run.py export.')
        resolved[name] = path
    return resolved
