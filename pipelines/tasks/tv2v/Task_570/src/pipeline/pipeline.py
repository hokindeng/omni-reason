"""Deterministic sample writer. No cloud publication or Gate decisions."""
from contextlib import ExitStack
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import uuid

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from .config import ARCHIVES, ENCODING, PREFIX, PROMPT, SOURCE_LOCK, TASK_ID, TASK_NAME, TASK_ROOT, candidates
from .media import distortion, encode, inspect_video
from .source import SourceArchive, ensure_archive, require_ec2, sha256

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()

def digest(value):
    import hashlib
    return hashlib.sha256(canonical(value)).hexdigest()

def code_inventory():
    return {str(p.relative_to(TASK_ROOT)): sha256(p) for p in sorted(TASK_ROOT.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.pyc')}

def runtime():
    lock = json.loads((TASK_ROOT / 'config/runtime-lock.json').read_text())
    result = {'python': platform.python_version(), 'packages': {}, 'binaries': {}}
    if result['python'] != lock['python']:
        raise ValueError('Python runtime differs from lock')
    for line in (TASK_ROOT / 'requirements.txt').read_text().splitlines():
        name, version = line.split('==')
        observed = importlib.metadata.version(name)
        if version != observed:
            raise ValueError('Dependency differs from lock: ' + name)
        result['packages'][name] = observed
    for name in ('ffmpeg', 'ffprobe'):
        path = shutil.which(name)
        if not path or sha256(path) != lock[name + '_sha256']:
            raise ValueError('Media tool differs from runtime lock: ' + name)
        result['binaries'][name] = {'sha256': lock[name + '_sha256'], 'version': subprocess.check_output([name, '-version'], text=True).splitlines()[0]}
    return result

def resolve_provenance(stage, merged_generation_commit=None):
    inventory = code_inventory()
    if stage == 'development':
        return {'commit': None, 'working_files_sha256': digest(inventory), 'files': inventory}
    repo = Path(subprocess.check_output(['git', '-C', str(TASK_ROOT), 'rev-parse', '--show-toplevel'], text=True).strip())
    commit = resolve_clean_commit(repo)
    relative = str(TASK_ROOT.relative_to(repo))
    tracked = subprocess.check_output(['git', '-C', str(repo), 'ls-tree', '-r', '--name-only', commit, '--', relative], text=True).splitlines()
    expected = {str(Path(relative) / name) for name in inventory}
    if set(tracked) != expected or not tracked:
        raise ValueError('Producing commit must contain the complete task implementation')
    if stage == 'full' and merged_generation_commit != commit:
        raise ValueError('Full requires the exact externally verified merged Gate B commit')
    return {'commit': commit, 'working_files_sha256': digest(inventory), 'files': inventory}

def source_uri(row, role):
    record = ARCHIVES[f'{row["split"]}_{role}.zip']
    return f's3://{record["bucket"]}/{record["key"]}?versionId={record["version_id"]}#{row["split"]}/{row["split"]}_{role}/{row["sequence"]}/'

def metadata(row, commit):
    value = {'schema_version': '1.2', 'sample_id': row['sample_id'],
        'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'v2v'},
        'source': {'dataset': 'REDS', 'split': 'train' if row['split'] == 'train' else 'validation',
                   'sample_id': f'{row["split"]}/{row["sequence"]}', 'uri': source_uri(row, 'sharp')},
        'media': {role: {'file': role + '_video.mp4', 'width': 1280, 'height': 720, 'fps': 24, 'num_frames': 100} for role in ('input', 'target')},
        'pipeline': {'name': PREFIX + '_data-pipeline', 'version': '1.0.0', 'commit': commit},
        'optional': {'target_source_uri': source_uri(row, 'blur')},
        'identity': {}}
    value['identity']['sample_fingerprint'] = compute_sample_fingerprint(value)
    if commit is not None:
        validate_metadata(value, sample_id=row['sample_id'], expected_commit=commit, require_1_2=True)
    return value

def record_bytes(row, provenance, stage):
    item = metadata(row, provenance['commit'])
    if stage == 'development':
        item = {'schema': 'task570-development-record/1', 'formal': False,
                'working_code_sha256': provenance['working_files_sha256'], 'candidate_metadata_not_formal': item}
    return (json.dumps(item, ensure_ascii=False, indent=2) + '\n').encode()

def expected_names(stage):
    return {'input_video.mp4', 'target_video.mp4', 'prompt.txt', 'development.json' if stage == 'development' else 'metadata.json'}

def validate_existing(path, row, provenance, stage, receipt):
    if path.is_symlink() or not path.is_dir() or {p.name for p in path.iterdir()} != expected_names(stage):
        raise ValueError('Existing output is partial or contains extra files')
    if any(p.is_symlink() or not p.is_file() or p.stat().st_size == 0 for p in path.iterdir()):
        raise ValueError('Empty or nonregular output file')
    record = 'development.json' if stage == 'development' else 'metadata.json'
    if (path / record).read_bytes() != record_bytes(row, provenance, stage):
        raise ValueError('Existing sample source/code/metadata identity differs')
    if (path / 'prompt.txt').read_bytes() != PROMPT.encode():
        raise ValueError('Existing Prompt bytes differ')
    if not receipt.is_file():
        raise ValueError('Existing output has no independently retained completion hashes')
    recorded = json.loads(receipt.read_text())
    hashes = {p.name: sha256(p) for p in sorted(path.iterdir())}
    if hashes != recorded['sha256'] or recorded['sample_id'] != row['sample_id']:
        raise ValueError('Existing output hashes differ from completion receipt')
    observed = {role: inspect_video(path / (role + '_video.mp4')) for role in ('input', 'target')}
    return {'sample_id': row['sample_id'], 'action': 'skipped', 'sha256': hashes, 'media': observed,
            'bytes': sum(p.stat().st_size for p in path.iterdir())}

def write_exclusive(path, value):
    with Path(path).open('xb') as stream:
        stream.write(value)

def build_one(row, output, reports, provenance, stage, get_archive):
    path = output / row['sample_id']
    receipt = reports / (row['sample_id'] + '.completion.json')
    if path.exists():
        return validate_existing(path, row, provenance, stage, receipt)
    if receipt.exists():
        raise ValueError('Completion receipt exists without output; investigate before regeneration')
    # Build in the final local directory with exclusive mkdir. On failure preserve it;
    # the next invocation rejects it instead of overwriting or hiding a partial sample.
    path.mkdir()
    metrics = {}
    for media_role, raw_role in [('input', 'sharp'), ('target', 'blur')]:
        archive = get_archive(f'{row["split"]}_{raw_role}.zip')
        video = path / (media_role + '_video.mp4')
        encode(archive, row['sequence'], video)
        metrics[media_role] = {**inspect_video(video), 'source_encoding_probes': distortion(video, archive, row['sequence'])}
    record = 'development.json' if stage == 'development' else 'metadata.json'
    write_exclusive(path / 'prompt.txt', PROMPT.encode())
    write_exclusive(path / record, record_bytes(row, provenance, stage))
    hashes = {p.name: sha256(p) for p in sorted(path.iterdir())}
    value = {'sample_id': row['sample_id'], 'action': 'generated', 'sha256': hashes,
             'media': metrics, 'bytes': sum(p.stat().st_size for p in path.iterdir())}
    write_exclusive(receipt, canonical(value))
    return value

def generate(*, raw_dir, output_dir, report_dir, stage='validation', num_samples=None, candidate_ids=None, merged_generation_commit=None):
    rows = candidates(num_samples, candidate_ids)
    require_ec2()
    provenance = resolve_provenance(stage, merged_generation_commit)
    environment = runtime()
    raw, output, reports = [Path(p).resolve() for p in (raw_dir, output_dir, report_dir)]
    for path in (raw, output, reports):
        if path == TASK_ROOT or TASK_ROOT in path.parents:
            raise ValueError('Runtime data must be outside the task checkout')
    for a, b in [(raw, output), (raw, reports), (output, reports)]:
        if a == b or a in b.parents or b in a.parents:
            raise ValueError('Raw/output/report directories must be disjoint')
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    identity = {'schema': 'task570-local-generation/1', 'stage': stage, 'provenance': provenance,
                'runtime': environment, 'source_lock_sha256': digest(SOURCE_LOCK),
                'config': ENCODING, 'candidate_ids': [r['index'] for r in rows]}
    # Per-directory binding prevents source/code/stage drift even when selections differ.
    binding = {k: v for k, v in identity.items() if k != 'candidate_ids'}
    bound = reports / 'run-binding.json'
    if bound.exists():
        if bound.read_bytes() != canonical(binding):
            raise ValueError('Existing output run binding differs')
    else:
        write_exclusive(bound, canonical(binding))
    archives = {}
    results = []
    try:
        def get_archive(name):
            if name not in archives:
                path = ensure_archive(raw, name)
                archives[name] = SourceArchive(path, name)
                print(json.dumps({'event': 'source_verified', 'archive': name}), flush=True)
            return archives[name]
        for row in rows:
            result = build_one(row, output, reports, provenance, stage, get_archive)
            results.append(result)
            print(json.dumps({'event': 'sample', 'sample_id': row['sample_id'], 'action': result['action']}), flush=True)
    finally:
        for archive in archives.values():
            archive.close()
    report = {**identity, 'samples': results, 'sample_count': len(results),
              'payload_object_count': 4*len(results), 'payload_bytes': sum(r['bytes'] for r in results),
              'formal_manifest_sealed': False}
    path = reports / ('invocation-' + uuid.uuid4().hex + '.json')
    write_exclusive(path, canonical(report))
    print(json.dumps({'event': 'complete', 'report': str(path), 'sample_count': len(results)}), flush=True)
    return report
