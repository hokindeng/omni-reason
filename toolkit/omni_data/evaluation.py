"""Explicit output import and offline Core aggregation; no model/API calls."""
from pathlib import Path
from collections import Counter
import csv
import json
import re
from . import core, metadata, media

OUTCOMES = {'Pass', 'Fail', 'insufficient_evidence', 'execution_failure'}
MISSING = {'missing', 'unsupported', 'source_missing', 'generation_failure'}


def read_rows(path):
    path = Path(path)
    if path.suffix == '.csv':
        with path.open(newline='', encoding='utf-8') as stream: return list(csv.DictReader(stream))
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def benchmark(path):
    data = metadata.load(path)
    core.require(data.get('schema') == 'omni-core-benchmark/1', 'unsupported benchmark manifest')
    core.require(data.get('setting') in {'full', 'mini'}, 'setting must be full or mini')
    core.require(data.get('threshold') == (3 if data['setting'] == 'full' else 1), 'Core threshold differs from declared setting')
    seen, tasks = set(), set()
    core.require(isinstance(data.get('tasks'), list) and data['tasks'], 'empty task denominator')
    for task in data['tasks']:
        core.require(task['task_key'] not in tasks, 'duplicate task denominator'); tasks.add(task['task_key'])
        ids = task['sample_ids']
        core.require(isinstance(ids, list) and ids and len(ids) <= (5 if data['setting'] == 'full' else 1), 'invalid sample slots')
        for sid in ids:
            metadata.path_name(sid)
            key = (task['task_key'], sid)
            core.require('/' not in sid and key not in seen, 'duplicate or unsafe task/sample identity')
            seen.add(key)
    return data


def prepare(root, output, setting='full'):
    _, records = core.samples(root)
    selected = records[:1] if setting == 'mini' else records[:5]
    task = selected[0][1]['task']
    manifest = {'schema': 'omni-core-benchmark/1', 'benchmark_id': 'user-development-example',
                'scope': 'synthetic development fixture; not a frozen paper benchmark',
                'setting': setting, 'threshold': 1 if setting == 'mini' else 3,
                'tasks': [{'task_key': task['modality'] + ':' + task['id'],
                           'sample_ids': [md['sample_id'] for _, md in selected]}],
                'sample_fingerprints': {md['sample_id']: md['identity']['sample_fingerprint'] for _, md in selected}}
    core.put(Path(output), core.canonical(manifest))
    return {'status': 'PASS', 'tasks': 1, 'samples': len(selected)}


def import_outputs(benchmark_path, directory, output, model, run, status_file=None):
    spec = benchmark(benchmark_path)
    directory = Path(directory)
    core.require(directory.is_dir() and not directory.is_symlink(), 'output directory missing or symlink')
    states = metadata.load(status_file) if status_file else {}
    expected = [(task['task_key'], sid) for task in spec['tasks'] for sid in task['sample_ids']]
    counts = Counter(sid for _, sid in expected)
    state_keys = {task + '/' + sid for task, sid in expected} | {sid for _, sid in expected if counts[sid] == 1}
    core.require(isinstance(states, dict) and set(states) <= state_keys and set(states.values()) <= MISSING, 'invalid/ambiguous non-generated status mapping')
    paths = {}
    for task, sid in expected:
        folder = task.replace(':', '-')
        metadata.path_name(folder)
        core.require('/' not in folder, 'task key cannot contain directory separators')
        paths[task, sid] = (folder + '/' if spec.get('sample_map') or counts[sid] > 1 else '') + sid + '.mp4'
    core.require(len(set(paths.values())) == len(paths), 'task keys collide in output directory mapping')
    observed = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file() or p.is_symlink()}
    core.require(observed <= set(paths.values()), 'unrecognized output filename; use manifest task/sample mapping')
    rows = []
    for task, sid in expected:
        path = core.safe(directory, paths[task, sid])
        state = states.get(task + '/' + sid, states.get(sid) if counts[sid] == 1 else None)
        core.require(not (task + '/' + sid in states and sid in states), 'duplicate status aliases')
        row = {'sample_id': sid, 'task_key': task, 'model': model, 'run': run}
        if path.exists():
            core.require(state is None and path.is_file(), 'generated output conflicts with declared non-generated status')
            row.update(status='generated', output_sha256=metadata.sha_file(path),
                       bytes=path.stat().st_size, media=media.probe(path))
        else:
            row.update(status=state or 'missing', output_sha256=None)
        rows.append(row)
    record = {'schema': 'omni-output-import/1', 'benchmark_sha256': metadata.sha_file(benchmark_path),
              'model': model, 'run': run, 'rows': rows}
    core.put(Path(output), core.canonical(record))
    return {'status': 'PASS', 'samples': len(rows), 'coverage': dict(Counter(r['status'] for r in rows)),
            'scoring': 'NOT_RUN; supply judgments bound to these output hashes'}


def recompute(benchmark_path, judgments, output, imports=None, model=None, run=None):
    spec = benchmark(benchmark_path)
    expected = {(task['task_key'], sid) for task in spec['tasks'] for sid in task['sample_ids']}
    source = read_rows(judgments)
    if model is not None: source = [r for r in source if r.get('model') == model]
    if run is not None: source = [r for r in source if r.get('run') == run]
    if source:
        models, runs = {r.get('model') for r in source}, {r.get('run') for r in source}
        core.require(len(models) == len(runs) == 1 and None not in models | runs, 'select exactly one explicit model/run')
        actual_model, actual_run = next(iter(models)), next(iter(runs))
    else:
        # Pending native Judge runs export no decisions. Preserve their coverage
        # using a content-bound import rather than inventing scored outcomes.
        core.require(imports, 'no judgments selected; supply a bound output import for unjudged coverage')
        identity = metadata.load(imports)
        actual_model, actual_run = identity.get('model'), identity.get('run')
        core.require(all(isinstance(v, str) and v for v in (actual_model, actual_run)), 'import requires explicit model/run')
        core.require((model is None or model == actual_model) and (run is None or run == actual_run), 'import model/run mismatch')
    imported = None
    if imports:
        binding = metadata.load(imports)
        core.require(binding.get('schema') == 'omni-output-import/1' and binding.get('benchmark_sha256') == metadata.sha_file(benchmark_path), 'output import belongs to another benchmark')
        core.require((binding['model'], binding['run']) == (actual_model, actual_run), 'import model/run mismatch')
        imported = {}
        for row in binding['rows']:
            key = (row['task_key'], row['sample_id'])
            core.require(key not in imported and key in expected, 'duplicate or foreign imported sample')
            core.require((row['model'], row['run']) == (actual_model, actual_run), 'import row identity mismatch')
            core.require(row['status'] in MISSING | {'generated'}, 'invalid imported output state')
            if row['status'] == 'generated':
                core.require(isinstance(row.get('output_sha256'), str) and re.fullmatch(r'[0-9a-f]{64}', row['output_sha256']) and
                             type(row.get('bytes')) is int and row['bytes'] > 0, 'generated import lacks content identity')
            imported[key] = row
        core.require(set(imported) == set(expected), 'incomplete imported coverage record')
    rows = {}
    for row in source:
        sid = (row['task_key'], row['sample_id'])
        core.require(sid in expected, 'judgment is outside declared benchmark or wrong task')
        core.require(sid not in rows, 'duplicate task/sample judgment')
        core.require(row['outcome'] in OUTCOMES | MISSING, 'unknown outcome')
        if imported:
            ref = imported[sid]
            if ref['status'] == 'generated':
                core.require(row['output_sha256'] == ref['output_sha256'] and row['outcome'] in OUTCOMES, 'judgment output hash/status differs from imported video')
            else:
                core.require(row['outcome'] == ref['status'], 'non-generated output cannot become a scored Fail or Pass')
        rows[sid] = row
    per_task = []
    coverage = Counter()
    for task in spec['tasks']:
        counts = Counter()
        for sid in task['sample_ids']:
            sid = (task['task_key'], sid)
            outcome = rows[sid]['outcome'] if sid in rows else (imported[sid]['status'] if imported and imported[sid]['status'] in MISSING else 'unjudged')
            counts[outcome] += 1
        coverage.update(counts)
        per_task.append({'task_key': task['task_key'], 'sample_slots': len(task['sample_ids']),
                         'outcomes': dict(sorted(counts.items())), 'task_pass': counts['Pass'] >= spec['threshold']})
    passed = sum(t['task_pass'] for t in per_task)
    report = {'status': 'PASS_OFFLINE_CORE_AGGREGATION', 'benchmark_id': spec['benchmark_id'],
              'scope': spec.get('scope', 'See benchmark manifest for the evaluated scope'),
              'model': actual_model, 'run': actual_run, 'setting': spec['setting'],
              'benchmark_sha256': metadata.sha_file(benchmark_path), 'judgments_sha256': metadata.sha_file(judgments),
              'imports_sha256': metadata.sha_file(imports) if imports else None,
              'output_binding': 'MATCHED_IMPORT' if imports else 'NOT_CHECKED_AGAINST_MEDIA',
              'task_denominator': len(per_task), 'task_pass': passed, 'task_pass_rate': passed / len(per_task),
              'sample_slots': len(expected), 'records': len(rows),
              'judgments': sum(r['outcome'] in OUTCOMES for r in rows.values()),
              'non_generated_records': sum(r['outcome'] in MISSING for r in rows.values()),
              'coverage': dict(sorted(coverage.items())),
              'per_task': per_task, 'new_model_or_judge_calls': 0}
    core.put(Path(output), core.canonical(report))
    return report
