"""Independent compatibility implementation for published sample contracts.

Historical metadata is read without normalization. Logical fingerprints are
not content hashes: byte integrity is reported separately by the sample reader.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import re
import subprocess
from . import core, media

BASE = ['schema_version', 'sample_id', 'task', 'source', 'media']
TAIL = ['pipeline', 'optional', 'identity']
MEDIA = ['file', 'width', 'height', 'fps', 'num_frames']


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    def pairs(items):
        result = {}
        for key, value in items:
            core.require(key not in result, f'duplicate JSON key: {key}')
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f'non-finite JSON: {value}')))


def keys(value, names, field):
    core.require(isinstance(value, dict) and list(value) == names,
                 f'{field}: expected fields in order {names}')


def positive(value, field, integer=False):
    core.require(type(value) in ({int} if integer else {int, float}) and math.isfinite(value) and value > 0,
                 f'{field} must be a positive {"integer" if integer else "number"}')


def path_name(value):
    core.require(isinstance(value, str) and value and '\\' not in value,
                 'asset path must use relative POSIX components')
    core.require(all(part and part not in {'.', '..'} for part in value.split('/')),
                 'asset path contains empty or traversal components')
    return value


def fingerprint(md):
    fields = ['task', 'source', 'optional']
    if md['task']['modality'] == 'rv2v':
        fields.insert(2, 'reference')
    raw = json.dumps({k: md[k] for k in fields}, sort_keys=True, ensure_ascii=False,
                     separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def validate(md, sample_id=None, expected_commit=None):
    """Validate TV2V 1.1/1.2 or RV2V 1.0, including canonical key order."""
    core.require(isinstance(md, dict), 'metadata must be an object')
    modality = md.get('task', {}).get('modality')
    rv = modality == 'rv2v'
    core.require((modality, md.get('schema_version')) in {('v2v', '1.1'), ('v2v', '1.2'), ('rv2v', '1.0')},
                 'unsupported formal modality/version; preserve the original record')
    keys(md, BASE + (['reference'] if rv else []) + TAIL, 'metadata')
    keys(md['task'], ['id', 'name', 'modality'], 'task')
    core.require(all(isinstance(md['task'][k], str) and md['task'][k] for k in ['id', 'name']), 'empty task identity')
    sid = md['sample_id']
    core.require(isinstance(sid, str) and sid, 'empty sample identity')
    if sample_id is not None:
        core.require(sid == sample_id, 'sample directory identity mismatch')
    if rv:
        core.require(re.fullmatch(r'Task_[0-9]+', md['task']['id']) and
                     re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', md['task']['name']), 'invalid RV2V task identity')
        core.require(re.fullmatch(re.escape(md['task']['id'] + '_' + md['task']['name']) + r'_[0-9]{9}', sid),
                     'invalid RV2V sample identity')
    keys(md['source'], ['dataset', 'split', 'sample_id', 'uri'], 'source')
    core.require(all(isinstance(v, str) and v for v in md['source'].values()), 'empty source field')
    core.require(md['source']['uri'].startswith(('s3://', 'generator://')), 'unsupported source URI scheme')
    keys(md['media'], ['input', 'target'], 'media')
    for role, item in md['media'].items():
        keys(item, MEDIA, f'media.{role}')
        core.require(item['file'] == role + '_video.mp4', 'noncanonical media filename')
        for name in MEDIA[1:]:
            positive(item[name], f'media.{role}.{name}', name != 'fps')
    if rv:
        keys(md['reference'], ['directory', 'assets'], 'reference')
        core.require(md['reference']['directory'] == 'reference', 'Reference directory mismatch')
        assets = md['reference']['assets']
        core.require(isinstance(assets, list) and assets, 'Reference inventory is empty')
        paths = []
        for a in assets:
            keys(a, ['path', 'mime_type', 'bytes', 'sha256', 'properties'], 'Reference asset')
            rel = path_name(a['path'])
            core.require(rel.startswith('reference/') and all(not p.startswith('.') for p in rel.split('/')[1:]), 'invalid Reference path')
            paths.append(rel)
            core.require(isinstance(a['mime_type'], str) and re.fullmatch(r'[a-z0-9][a-z0-9!#$&^_.+\-]*/[a-z0-9][a-z0-9!#$&^_.+\-]*', a['mime_type']), 'invalid MIME type')
            positive(a['bytes'], 'Reference bytes', True)
            core.require(isinstance(a['sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', a['sha256']), 'invalid Reference hash')
            props = a['properties']
            core.require(isinstance(props, dict) and set(props) <= set(MEDIA[1:]), 'invalid Reference properties')
            needed = set(MEDIA[1:]) if a['mime_type'].startswith('video/') else {'width', 'height'} if a['mime_type'].startswith('image/') else set()
            core.require(needed <= set(props), 'missing Reference media properties')
            for name, value in props.items():
                positive(value, 'Reference ' + name, name != 'fps')
        core.require(paths == sorted(set(paths)), 'Reference paths must be unique and sorted')
    legacy = md['schema_version'] == '1.1'
    keys(md['pipeline'], ['name', 'version'] + ([] if legacy else ['commit']), 'pipeline')
    core.require(all(isinstance(md['pipeline'][k], str) and md['pipeline'][k] for k in ['name', 'version']), 'empty pipeline identity')
    if not legacy:
        core.require(isinstance(md['pipeline']['commit'], str) and re.fullmatch(r'[0-9a-f]{40}', md['pipeline']['commit']), 'pipeline.commit must be full lowercase Git SHA')
    if expected_commit is not None:
        core.require(not legacy and md['pipeline']['commit'] == expected_commit, 'pipeline commit not bound to expected revision')
    core.require(isinstance(md['optional'], dict), 'optional must be an object')
    keys(md['identity'], ['sample_fingerprint'], 'identity')
    core.require(md['identity']['sample_fingerprint'] == fingerprint(md), 'logical fingerprint mismatch')
    return {'profile': ('rv2v/' if rv else 'tv2v/') + md['schema_version'],
            'pipeline_commit': md['pipeline'].get('commit'),
            'commit_check': 'MATCHED_EXPECTED' if expected_commit else 'RECORDED_NOT_PROVEN' if not legacy else 'ABSENT_IN_LEGACY',
            'fingerprint_scope': 'logical_identity_not_core_media_bytes'}


def select_sample(root, task=None):
    """Find the first sample in deterministic path order; never skip broken samples."""
    root = Path(root)
    core.require(root.is_dir() and not root.is_symlink(), 'sample root must be a regular directory')
    if task is not None:
        core.require(re.fullmatch(r'(tv2v|rv2v):[^:\s]+', task),
                     'use a complete task key, for example tv2v:Task_14')
    def fail(error):
        raise error
    for directory, dirs, files in os.walk(root, topdown=True, onerror=fail, followlinks=False):
        path = Path(directory)
        dirs[:] = sorted(name for name in dirs if not name.startswith('.'))
        # os.walk lists dangling directory links among files. Check both groups
        # so a broken link cannot silently disappear from the search result.
        core.require(not any((path / name).is_symlink() for name in dirs + files
                             if not name.startswith('.')),
                     'sample search does not follow symlinks')
        if 'metadata.json' not in files:
            continue
        if task is not None:
            md = load(core.safe(path, 'metadata.json'))
            core.require(isinstance(md, dict), 'sample metadata must be an object')
            definition = md.get('task', {})
            core.require(isinstance(definition, dict), 'sample task must be an object')
            modality = definition.get('modality')
            modality = 'tv2v' if modality == 'v2v' else modality
            if f"{modality}:{definition.get('id')}" != task:
                dirs[:] = []
                continue
        return path
    raise ValueError('No sample found' + (f' for {task}' if task else '') + f' under {root}')


def read_sample(path, probe=True, expected_commit=None, first=False, task=None):
    core.require(not (first and task is not None), 'choose either --first or --task')
    if first or task is not None:
        path = select_sample(path, task)
    path = Path(path)
    core.require(path.is_dir() and not path.is_symlink(), 'sample must be a regular directory')
    md = load(core.safe(path, 'metadata.json'))
    if md.get('schema_version') == core.SCHEMA:
        md = core.validate_sample(path)
        report = {'profile': core.SCHEMA, 'commit_check': 'DEVELOPMENT_SOURCE_HASH'}
    else:
        report = validate(md, path.name, expected_commit)
        expected = {'input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json'}
        if md['task']['modality'] == 'rv2v':
            expected.add('reference')
        core.require({p.name for p in path.iterdir()} == expected, 'sample root entries differ from contract')
        for name in expected - {'reference'}:
            p = core.safe(path, name)
            core.require(p.is_file() and p.stat().st_size > 0, f'missing/empty core file: {name}')
        core.require(core.safe(path, 'prompt.txt').read_text(encoding='utf-8').strip(), 'empty prompt')
        references = md.get('reference', {}).get('assets', [])
        if references:
            refroot = core.safe(path, 'reference')
            observed = set()
            for p in refroot.rglob('*'):
                core.require(not p.is_symlink(), 'Reference symlink forbidden')
                if p.is_file(): observed.add(p.relative_to(path).as_posix())
            core.require(observed == {a['path'] for a in references}, 'Reference inventory mismatch')
            for a in references:
                p = core.safe(path, a['path'])
                core.require(p.stat().st_size == a['bytes'] and sha_file(p) == a['sha256'], 'Reference content mismatch')
                if probe and a['mime_type'].startswith(('image/', 'video/')):
                    actual = media.probe(p)
                    core.require(all(k in actual and math.isclose(actual[k], v, rel_tol=1e-6) for k, v in a['properties'].items()), 'Reference media mismatch')
        if probe:
            for role, item in md['media'].items():
                actual = media.probe(path / item['file'])
                core.require(all(k in actual and math.isclose(actual[k], item[k], rel_tol=1e-6) for k in MEDIA[1:]), f'{role} media differs from recorded metadata')
    assets = {}
    for p in sorted(path.rglob('*')):
        core.require(not p.is_symlink(), 'sample symlink forbidden')
        if p.is_file(): assets[p.relative_to(path).as_posix()] = {'bytes': p.stat().st_size, 'sha256': sha_file(p)}
    return {'sample_directory': str(path.absolute()),
            'prompt': (path / 'prompt.txt').read_text(encoding='utf-8'),
            'metadata': md, 'validation': report, 'content': assets,
            'content_hashes': 'measured_now; compare with a trusted release manifest for authenticity'}


def copy_sample(source, output):
    """Byte-preserving round trip, with no schema upgrade or source mutation."""
    source, output = Path(source), Path(output)
    result = read_sample(source)
    destination = output / source.name
    core.require(destination.resolve() != source.resolve(), 'copy destination must differ from source')
    for rel in result['content']:
        core.put(core.safe(destination, rel), (source / rel).read_bytes())
    copied = read_sample(destination)
    core.require(copied['content'] == result['content'], 'copied sample differs')
    return {'status': 'PASS', 'sample_id': source.name, 'profile': result['validation']['profile'],
            'files': len(result['content']), 'metadata_bytes_preserved': True}


def write_metadata(draft, output, production_repo):
    """Write NEW formal metadata using an actual clean repository revision.

    This verifies the declared revision, not historical production or rights.
    Legacy 1.1 is preserved only through copy_sample, never manufactured here.
    """
    repo = Path(production_repo).resolve()
    status = subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=all'], text=True)
    core.require(not status, 'formal metadata requires a clean production repository')
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    md = load(draft)
    core.require(md.get('schema_version') in {'1.2', '1.0'}, 'new writing supports TV2V 1.2 / RV2V 1.0 only')
    md['pipeline']['commit'] = commit
    md['identity'] = {'sample_fingerprint': fingerprint(md)}
    report = validate(md, expected_commit=commit)
    raw = (json.dumps(md, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    core.put(Path(output), raw)
    return {'status': 'PASS', **report, 'sha256': core.digest(raw), 'historical_production_proven': False}
