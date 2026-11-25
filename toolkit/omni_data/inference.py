"""Retrieve recorded outputs for explicit model/task selections."""
import hashlib
import json
from pathlib import Path

from . import core, remote, selection


def directory(s3, root, split):
    doc = selection.read(s3, root.rstrip('/') + '/inference/task-downloads.json')
    if doc.get('schema') != 'omni-inference-task-directory/1':
        raise ValueError('Unexpected inference directory')
    rows = [r for r in doc['groups'] if r['split'] == split]
    if len({r['model'] for r in rows}) != len(rows):
        raise ValueError('Duplicate inference model')
    return rows


def groups(s3, root, split, models):
    if not models: raise ValueError('Select --model explicitly; list models with python toolkit/run.py outputs')
    available = {r['model']: r for r in directory(s3, root, split)}
    unknown = set(models) - available.keys()
    if unknown: raise ValueError('Unknown model(s): ' + ', '.join(sorted(unknown)))
    result = []
    for name in dict.fromkeys(models):
        row = available[name]
        doc = selection.read(s3, row['manifest_uri'], row['manifest_identity'])
        if (doc.get('schema'), doc.get('kind'), doc.get('split'), doc.get('model')) != (
                'omni-task-catalog/1', 'inference', split, name):
            raise ValueError('Inference model catalog identity differs')
        result.append(doc)
    return result


def tasks(split='mini', model=None, search=None, modality=None, profile=None, release_root=selection.ROOT):
    s3 = remote.client(profile)
    if not model:
        return {'kind': 'inference', 'split': split, 'models': directory(s3, release_root, split),
                'media_downloaded': False}
    rows = []
    for group in groups(s3, release_root, split, model):
        for row in group['tasks']:
            if modality and not row['task_key'].startswith(modality + ':'): continue
            if search and search.lower() not in (row['task_key'] + ' ' + row.get('name', '')).lower(): continue
            rows.append({'model': group['model'], **row})
    return {'kind': 'inference', 'split': split, 'tasks': rows, 'count': len(rows), 'media_downloaded': False}


def download(output, task=None, all_tasks=False, split='mini', model=None, execute=False,
             max_bytes=1_000_000_000, profile=None, release_root=selection.ROOT):
    if max_bytes < 1: raise ValueError('Positive byte budget required')
    s3 = remote.client(profile); output = Path(output).absolute()
    chosen = []
    for group in groups(s3, release_root, split, model):
        chosen.extend((group['model'], row) for row in selection.choose(group['tasks'], task, all_tasks))
    if sum(r['bytes'] for _, r in chosen) > max_bytes:
        raise ValueError('Selected task bytes exceed --max-bytes')
    files = []; coverage = []; paths = set(); members = set()
    for name, row in chosen:
        doc = selection.read(s3, row['manifest_uri'], row['manifest_identity'])
        if (doc.get('schema'), doc.get('split'), doc.get('model'), doc.get('task_key')) != (
                'omni-inference-task/1', split, name, row['task_key']):
            raise ValueError('Inference task identity differs')
        if doc['samples'] + len(doc['missing']) != doc['expected_samples']:
            raise ValueError('Inference coverage differs')
        if len(doc['outputs']) != doc['samples'] or bool(doc['files']) != bool(doc['samples']):
            raise ValueError('Inference output inventory differs')
        prefix = f'inference/{split}/{name}/' + row['task_key'].replace(':', '/') + '/'
        for f in doc['files']:
            core.safe(output, f['path'])
            if not f['path'].startswith('.omni-packages/' + prefix) or f['path'] in paths:
                raise ValueError('Inference archive path conflicts with selection')
            paths.add(f['path'])
            for member in f['members']:
                core.safe(output, member['path'])
                if not member['path'].startswith(prefix) or member['path'] in members:
                    raise ValueError('Inference member escapes selected model/task')
                members.add(member['path'])
            files.append(f)
        if sum(f['bytes'] for f in doc['files']) != row['bytes']:
            raise ValueError('Inference task byte count differs')
        coverage.append({'model': name, 'task_key': row['task_key'], 'samples': doc['samples'],
                         'expected_samples': doc['expected_samples'], 'missing': doc['missing'],
                         'outputs': doc['outputs']})
    total = sum(f['bytes'] for f in files)
    if total > max_bytes: raise ValueError('Selected task bytes exceed --max-bytes')
    report = {'kind': 'inference', 'split': split, 'mode': 'download' if execute else 'preview',
              'selection': coverage, 'samples': sum(r['samples'] for r in coverage),
              'expected_samples': sum(r['expected_samples'] for r in coverage),
              'missing_samples': sum(len(r['missing']) for r in coverage),
              'files': len(files), 'selected_media_bytes': total, 'output': str(output),
              'scope': 'Recorded outputs for selected model/task pairs; not a new generation or a complete benchmark score'}
    if not execute: return report
    output.mkdir(parents=True, exist_ok=True)
    counts = dict(downloaded=0, reused=0, resumed_files=0, network_media_bytes=0, extracted_files=0)
    for f in files:
        r = remote.download(s3, f['source'], output, f['path'], f['bytes'], expected_sha=f['sha256'])
        counts['downloaded'] += r['status'] == 'DOWNLOADED'
        counts['reused'] += r['status'] == 'REUSED'
        counts['resumed_files'] += r.get('resumed_from', 0) > 0
        counts['network_media_bytes'] += r['network_bytes']
        counts['extracted_files'] += len(selection.extract_task(core.safe(output, f['path']), output, f['members']))
    report.update(status='PASS', **counts)
    token = hashlib.sha256(json.dumps({'split': split, 'selection': coverage}, sort_keys=True).encode()).hexdigest()[:16]
    remote.atomic_json(output / ('inference-download-' + token + '.json'), report)
    return report
