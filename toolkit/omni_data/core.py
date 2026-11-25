"""Development-profile contract, shared writer and read-only validator."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import re
from . import media

SCHEMA = 'omni-reason-dev/0.1'


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def safe(root, relative):
    path = PurePosixPath(relative)
    require(relative and not path.is_absolute() and '..' not in path.parts and '\\' not in relative,
            f'unsafe relative path: {relative}')
    target = root.joinpath(*path.parts)
    require(not root.is_symlink() and all(not p.is_symlink() for p in [target, *target.parents] if p == root or root in p.parents), 'symlinks are not sample assets')
    return target


def put(path, raw):
    require(not path.is_symlink(), 'will not write through symlink')
    if path.exists():
        require(path.is_file() and path.read_bytes() == raw, f'no-overwrite conflict: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(raw)


def file_inventory(sample):
    result = {}
    for path in sorted(sample.rglob('*')):
        require(not path.is_symlink(), f'symlink asset: {path.name}')
        if path.is_file() and path.relative_to(sample).as_posix() != 'metadata.json':
            raw = path.read_bytes()
            result[path.relative_to(sample).as_posix()] = {'bytes': len(raw), 'sha256': digest(raw)}
    return result


def fingerprint(metadata):
    return digest(canonical({k: v for k, v in metadata.items() if k != 'identity'}))


def sample_id(task, index):
    require(type(index) is int and 1 <= index <= 999999999, 'sample ordinal out of range')
    return f'{task["id"]}_{task["name"]}_{index:09d}'


def validate_task(task):
    for key in ['id', 'name']:
        require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', task.get(key, '')), f'invalid task {key}')
    require(task.get('modality') in {'tv2v', 'rv2v'}, 'task modality must be tv2v or rv2v')
    require(bool(task.get('description')), 'task description missing')
    if task['modality'] == 'rv2v':
        require(bool(task.get('reference_role')), 'declare the Reference role')


def writer(sample, task, ordinal, spec, config):
    """spec holds RGB frames, prompt, optional reference bytes and semantic facts."""
    width, height, fps = spec['width'], spec['height'], spec['fps']
    refs = spec.get('reference', {})
    require((task['modality'] == 'rv2v') == bool(refs), 'Reference/modality mismatch')
    require(spec['prompt'].strip(), 'empty instruction')
    files = {'input_video.mp4': media.encode_video(spec['input'], width, height, fps),
             'target_video.mp4': media.encode_video(spec['target'], width, height, fps),
             'prompt.txt': (spec['prompt'].strip() + '\n').encode()}
    for name, asset in refs.items():
        require(name.startswith('reference/'), 'Reference must be under reference/')
        safe(sample, name)
        files[name] = asset['bytes']
    inventory = {name: {'bytes': len(raw), 'sha256': digest(raw)} for name, raw in sorted(files.items())}
    md = {'schema_version': SCHEMA, 'sample_id': sample_id(task, ordinal), 'ordinal': ordinal, 'task': task,
          'source': {'dataset': spec.get('source_dataset', 'self-generated-geometric-demo'), 'split': 'development',
                     'sample_id': str(spec.get('source_sample_id', ordinal)), 'uri': spec.get('source_uri', f'generator://{task["name"]}/{ordinal}'),
                     'asset_origin': spec.get('asset_origin', 'entirely procedural; no external assets')},
          'media': {role: {'file': f'{role}_video.mp4', 'width': width, 'height': height, 'fps': fps,
                           'num_frames': len(spec[role])} for role in ['input', 'target']},
          'pipeline': {'name': task['name'], 'version': '0.1.0', 'source_sha256': config['source_sha256'],
                       'configuration_sha256': digest(canonical(config)), 'production_commit': None},
          'optional': {'semantic_facts': spec.get('facts', {}), 'seed': config['seed']}, 'assets': inventory}
    if refs:
        md['reference'] = {'directory': 'reference', 'role': task['reference_role'], 'assets': [
            {'path': name, 'mime_type': refs[name]['mime_type'], **inventory[name], 'properties': refs[name].get('properties', {})}
            for name in sorted(refs)]}
    md['identity'] = {'sample_fingerprint': fingerprint(md)}
    files['metadata.json'] = canonical(md)
    # Validate all surviving bytes before writing any missing byte during recovery.
    if sample.exists():
        existing = {p.relative_to(sample).as_posix(): p for p in sample.rglob('*') if p.is_file() or p.is_symlink()}
        require(set(existing) <= set(files), 'unexpected partial sample files')
        for name, path in existing.items():
            require(not path.is_symlink() and path.read_bytes() == files[name], f'partial sample conflict: {name}')
    for name, raw in files.items():
        put(safe(sample, name), raw)
    return md


def read_sample(sample):
    """Read metadata without importing any code named by a dataset."""
    sample = Path(sample)
    return json.loads(safe(sample, 'metadata.json').read_text())


def validate_sample(sample, expected_task=None, config=None):
    sample = Path(sample)
    md = read_sample(sample)
    require(md.get('schema_version') == SCHEMA, 'unsupported validation profile; historical files must not be relabeled')
    validate_task(md['task'])
    require(md['sample_id'] == sample.name == sample_id(md['task'], md['ordinal']), 'sample identity/directory mismatch')
    if expected_task is not None:
        require(md['task'] == expected_task, 'task definition mismatch')
    if config is not None:
        require(md['pipeline']['configuration_sha256'] == digest(canonical(config)), 'configuration binding mismatch')
        require(md['pipeline']['source_sha256'] == config['source_sha256'], 'source binding mismatch')
    inventory = file_inventory(sample)
    require(inventory == md['assets'], 'asset inventory/hash mismatch or missing file')
    core = {'input_video.mp4', 'target_video.mp4', 'prompt.txt'}
    refs = {name for name in inventory if name.startswith('reference/')}
    require(set(inventory) == core | refs and core <= set(inventory), 'canonical file layout mismatch')
    require(all(info['bytes'] > 0 for info in inventory.values()), 'empty asset')
    require((sample / 'prompt.txt').read_text().strip(), 'empty prompt')
    if md['task']['modality'] == 'rv2v':
        require(refs and md.get('reference', {}).get('role'), 'RV2V requires Reference assets and role')
        listed = md['reference']['assets']
        require([a['path'] for a in listed] == sorted(refs), 'Reference inventory mismatch')
        for asset in listed:
            require({k: asset[k] for k in ['bytes', 'sha256']} == inventory[asset['path']], 'Reference fingerprint mismatch')
            require(asset['mime_type'] in {'image/png', 'image/jpeg', 'video/mp4'}, 'unsupported Reference media type')
            actual = media.probe(safe(sample, asset['path']))
            require(all(k in actual and actual[k] == v for k, v in asset['properties'].items()), 'Reference media properties mismatch')
    else:
        require(not refs and 'reference' not in md, 'TV2V cannot depend on separate Reference')
    for role in ['input', 'target']:
        expected = md['media'][role]
        require(expected['file'] == f'{role}_video.mp4', 'canonical media filename mismatch')
        actual = media.probe(safe(sample, expected['file']))
        require(actual == {k: expected[k] for k in actual}, f'media properties mismatch: {role}')
    require(md.get('identity', {}).get('sample_fingerprint') == fingerprint(md), 'sample fingerprint mismatch')
    return md


def samples(root, check_index=True):
    root = Path(root)
    definition = json.loads(safe(root, 'dataset.json').read_text())
    require(definition['schema_version'] == SCHEMA, 'unsupported dataset profile')
    validate_task(definition['task'])
    dirs = sorted(safe(root, 'samples').iterdir())
    require(dirs and all(p.is_dir() and not p.is_symlink() for p in dirs), 'invalid/empty sample directory')
    result = []
    seen = set()
    for ordinal, path in enumerate(dirs, 1):
        md = validate_sample(path, definition['task'], definition['configuration'])
        require(md['sample_id'] not in seen and md['ordinal'] == ordinal, 'duplicate or non-contiguous sample identity')
        seen.add(md['sample_id'])
        result.append((path, md))
    if check_index:
        index = [json.loads(line) for line in safe(root, 'index.jsonl').read_text().splitlines() if line.strip()]
        ids = [r['sample_id'] for r in index]
        require(len(ids) == len(set(ids)), 'duplicate identity in dataset index')
        require(ids == [md['sample_id'] for _, md in result], 'index/sample inventory mismatch')
        for entry, (path, md) in zip(index, result):
            require(entry['sample_fingerprint'] == md['identity']['sample_fingerprint'], 'index fingerprint mismatch')
            prefix = path.relative_to(root).as_posix()
            for key, filename in [('input', 'input_video.mp4'), ('target', 'target_video.mp4'), ('prompt', 'prompt.txt'), ('metadata', 'metadata.json')]:
                require(entry[key] == prefix + '/' + filename, 'index file mapping mismatch')
            require(entry['reference'] == [prefix + '/' + a['path'] for a in md.get('reference', {}).get('assets', [])], 'index Reference mapping mismatch')
    return definition, result
