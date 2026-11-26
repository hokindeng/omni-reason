"""Prepare fixed benchmark samples, bind outputs and convert GPT-as-Judge runs.

SPDX-License-Identifier: Apache-2.0
Full preparation may fetch small S3 indexes. This adapter does not generate
videos, call a Judge service or make scoring decisions.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import re
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULE = Path(__file__).resolve().parent
if (ROOT / 'toolkit/omni_data').is_dir():
    sys.path.insert(0, str(ROOT / 'toolkit'))
from omni_data import core, evaluation, metadata


def rows(path):
    """Read JSONL, rejecting duplicate keys and non-finite JSON values."""
    def pairs(items):
        result = {}
        for key, value in items:
            core.require(key not in result, 'duplicate JSON key: ' + key)
            result[key] = value
        return result
    return [json.loads(line, object_pairs_hook=pairs,
                       parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def identity(row, field='task_key'):
    task, sample = row[field], row['sample_id']
    core.require(isinstance(task, str) and isinstance(sample, str), 'task/sample IDs must be strings')
    return task, sample


def unique(items, field='task_key'):
    result = {}
    for row in items:
        key = identity(row, field)
        core.require(key not in result, 'duplicate task/sample identity: ' + str(key))
        result[key] = row
    return result


def write_jsonl(path, items):
    raw = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n'
                  for row in items).encode()
    core.put(Path(path), raw)


def core_snapshot(pack):
    """Reproduce the pinned Core plugin's snapshot without importing API SDKs."""
    approval = pack.get('approval', {})
    core.require(approval.get('state') in {'approved', 'released_task_information'},
                 'core pack must contain released or approved task definitions')
    approved = approval.get('approved_tasks') or []
    tasks = {}
    for key, task in pack['tasks'].items():
        if approved and key not in approved:
            continue
        description = task.get('rubric', {}).get('task_core_zh')
        core.require(isinstance(description, str) and description.strip(), 'task core is missing: ' + key)
        tasks[key] = description
    value = {'pack_id': pack['pack_id'], 'pack_version': pack['pack_version'], 'tasks': tasks}
    return json.dumps(value, ensure_ascii=False, indent=2).encode()


def prepare(view, output, samples=None, release_manifest=None, common_mini=False,
            task=None, profile=None, release_root='s3://omni-reason-1/releases/v1.0.0/'):
    """Prepare the fixed denominator; downloaded Full indexes are hash-bound."""
    selected_tasks = task
    core.require(release_root.rstrip('/').rsplit('/', 1)[-1] == 'v1.0.0',
                 'This code release prepares v1.0.0 benchmark identities')
    splits = metadata.load(MODULE / 'task-splits.json')
    expected_tasks = set(splits['additional170' if view == 'full/transfer' else 'main170'])
    if view == 'mini':
        core.require(samples is None and release_manifest is None, 'Mini uses the shipped fixed index')
        index = MODULE / 'indexes/mini.json'
        items = metadata.load(index)['items']
        provenance = {'index_sha256': metadata.sha_file(index)}
    else:
        shipped = MODULE / 'indexes' / view.replace('/', '-')
        if samples is None and release_manifest is None and (shipped / 'samples.jsonl').is_file():
            samples, release_manifest = shipped / 'samples.jsonl', shipped / 'manifest.json'
        if samples is None and release_manifest is None:
            from omni_data import remote, selection
            s3 = remote.client(profile)
            uri = release_root.rstrip('/') + '/benchmark/' + view + '/'
            fetched = selection.read(s3, uri + 'manifest.json')
            core.require(fetched.get('schema') == 'omni-benchmark-release/1' and fetched.get('view') == view,
                         'Unexpected remote benchmark manifest/view')
            raw = core.canonical(fetched)
            cache = Path(output).parent / '.omni-benchmark' / hashlib.sha256(raw).hexdigest()
            release_manifest = cache / 'manifest.json'
            core.put(release_manifest, raw)
            bucket, key = selection.location(uri + 'samples.jsonl')
            head = s3.head_object(Bucket=bucket, Key=key)
            core.require(head['ContentLength'] <= 16 << 20, 'Benchmark index is too large')
            remote.download(s3, {'bucket': bucket, 'key': key, 'version_id': head.get('VersionId', 'null')},
                            cache, 'samples.jsonl', head['ContentLength'], expected_sha=fetched['samples_sha256'])
            samples = cache / 'samples.jsonl'
        core.require(samples is not None and release_manifest is not None,
                     'Full needs --samples and --release-manifest from the same view')
        manifest = metadata.load(release_manifest)
        core.require(manifest.get('schema') == 'omni-benchmark-release/1'
                     and manifest.get('view') == view
                     and manifest.get('samples_sha256') == metadata.sha_file(samples),
                     'Full sample index does not match the release manifest/view')
        items = rows(samples)
        core.require(manifest.get('tasks') == 170 and manifest.get('samples') == len(items),
                     'Full release counts differ')
        provenance = {'index_sha256': metadata.sha_file(samples),
                      'release_manifest_sha256': metadata.sha_file(release_manifest)}
    indexed = unique(items)
    wanted = {'mini': 170, 'full/main': 850, 'full/transfer': 849}[view]
    core.require(len(items) == wanted and {task for task, _ in indexed} == expected_tasks,
                 'fixed benchmark task roster/sample count differs')
    source_ids = set()
    by_task = defaultdict(list)
    for (task, sid), item in indexed.items():
        core.require(item.get('view') == view and re.fullmatch(r'00000[1-5]', sid),
                     'unexpected benchmark view/sample slot')
        source_id = item['source_sample_id']
        modality, task_id = task.split(':', 1)
        expected_dir = '/'.join([view, modality, task_id, source_id])
        core.require(item['directory'] == expected_dir, 'sample directory does not match task/source identity')
        metadata.path_name(expected_dir)
        core.require((task, source_id) not in source_ids, 'one source sample occupies multiple slots')
        source_ids.add((task, source_id)); by_task[task].append(sid)
    if view == 'mini':
        core.require(all(ids == ['000001'] for ids in by_task.values()), 'Mini must select the fixed first slot')
    elif view == 'full/main':
        core.require(all(sorted(ids) == ['000001', '000002', '000003', '000004', '000005']
                         for ids in by_task.values()), 'Main requires five fixed slots per task')
    if common_mini:
        core.require(not selected_tasks, 'Choose the paper common subset or explicit tasks, not both')
        core.require(view == 'mini', '--common-mini is only valid for Mini')
        common_path = (ROOT / 'paper/inference/indexes/mini-common.json'
                       if MODULE.name == 'benchmark' else MODULE / 'indexes/mini-common.json')
        common = unique(metadata.load(common_path)['items'])
        core.require(len(common) == 141 and set(common) < set(indexed), 'invalid fixed common Mini subset')
        items = [row for row in items if identity(row) in common]
        provenance['common_index_sha256'] = metadata.sha_file(common_path)
    subset = ''
    if selected_tasks:
        selected = set(selected_tasks)
        core.require(selected <= {r['task_key'] for r in items}, 'Selected task is outside this benchmark view')
        items = [r for r in items if r['task_key'] in selected]
        subset = '/subset-' + hashlib.sha256(core.canonical(sorted(selected))).hexdigest()[:12]
    tasks = defaultdict(list)
    for item in items:
        tasks[item['task_key']].append(item['sample_id'])
    result = {'schema': 'omni-core-benchmark/1',
              'benchmark_id': 'omni-reason-bench-v1.0.0/' + view + ('-common141' if common_mini else '') + subset,
              'scope': 'Selected tasks only; not a complete official benchmark score' if selected_tasks else 'fixed released benchmark identities; no new scores',
              'setting': 'mini' if view == 'mini' else 'full',
              'threshold': 1 if view == 'mini' else 3,
              'tasks': [{'task_key': task, 'sample_ids': sorted(ids)} for task, ids in sorted(tasks.items())],
              'sample_map': items, 'source_index': provenance}
    core.put(Path(output), core.canonical(result))
    evaluation.benchmark(output)
    return {'status': 'PASS', 'tasks': len(tasks), 'samples': len(items), 'benchmark': str(output)}


def imported(benchmark, imports):
    spec = evaluation.benchmark(benchmark)
    record = metadata.load(imports)
    core.require(record.get('schema') == 'omni-output-import/1'
                 and record.get('benchmark_sha256') == metadata.sha_file(benchmark),
                 'import belongs to another benchmark')
    core.require(all(isinstance(record.get(k), str) and record[k] for k in ['model', 'run']),
                 'explicit model/run required')
    indexed = unique(record['rows'])
    expected = {(task['task_key'], sid) for task in spec['tasks'] for sid in task['sample_ids']}
    core.require(set(indexed) == expected, 'import does not cover every declared sample slot')
    for row in indexed.values():
        core.require((row.get('model'), row.get('run')) == (record['model'], record['run']),
                     'import row model/run mismatch')
        core.require(row.get('status') in evaluation.MISSING | {'generated'}, 'unknown imported state')
        if row['status'] == 'generated':
            core.require(re.fullmatch(r'[0-9a-f]{64}', row.get('output_sha256') or '')
                         and type(row.get('bytes')) is int and row['bytes'] > 0,
                         'generated import lacks valid hash/size')
        else:
            core.require(row.get('output_sha256') is None, 'non-generated import must not bind a video')
    return spec, record, indexed


def make_input(benchmark, imports, data_root, outputs, output, binding, core_pack=None):
    spec, record, indexed = imported(benchmark, imports)
    data_root, outputs = Path(data_root).resolve(), Path(outputs).resolve()
    core_pack = Path(core_pack or MODULE / 'judge/plugins/core/src/videoeval_core/packs/task-cores.json')
    pack = metadata.load(core_pack)
    snapshot = core_snapshot(pack)
    approved_tasks = set(json.loads(snapshot)['tasks'])
    if 'sample_map' in spec:
        mapping = unique(spec['sample_map'])
        core.require(set(mapping) == set(indexed), 'sample map differs from benchmark')
        locations = {key: core.safe(data_root, item['directory']) for key, item in mapping.items()}
    else:
        _, records = core.samples(data_root)
        locations = {}
        for path, md in records:
            key = (md['task']['modality'] + ':' + md['task']['id'], md['sample_id'])
            core.require(key not in locations, 'duplicate dataset identity')
            locations[key] = path
        core.require(set(indexed) <= set(locations), 'custom dataset lacks declared sample identities')
    counts = Counter(sid for _, sid in indexed)
    prepared = []
    for (task, sid), row in indexed.items():
        if row['status'] != 'generated':
            continue
        core.require(task in approved_tasks, 'task has no released definition in --core-pack: ' + task)
        sample = locations[task, sid]
        report = metadata.read_sample(sample, probe=False)
        md = report['metadata']
        actual_modality = 'tv2v' if md['task']['modality'] == 'v2v' else md['task']['modality']
        core.require(actual_modality + ':' + md['task']['id'] == task, 'sample task differs from benchmark')
        if 'sample_map' in spec:
            core.require(md['sample_id'] == mapping[task, sid]['source_sample_id'], 'source sample identity differs')
        relative = (task.replace(':', '-') + '/' if spec.get('sample_map') or counts[sid] > 1 else '') + sid + '.mp4'
        generated = core.safe(outputs, relative)
        core.require(generated.is_file() and generated.stat().st_size == row['bytes']
                     and metadata.sha_file(generated) == row['output_sha256'], 'output changed since import')
        refs = [str(core.safe(sample, asset['path']).resolve()) for asset in md.get('reference', {}).get('assets', [])]
        prepared.append({'task_id': task, 'sample_id': sid, 'prompt': report['prompt'],
                         'input': str(core.safe(sample, md['media']['input']['file']).resolve()),
                         'target': str(core.safe(sample, md['media']['target']['file']).resolve()),
                         'reference': refs or None, 'output': str(generated.resolve())})
    core.require(prepared, 'no generated videos to judge; preserve the import coverage record')
    write_jsonl(output, prepared)
    receipt = {'schema': 'omni-judge-binding/1', 'benchmark_sha256': metadata.sha_file(benchmark),
               'imports_sha256': metadata.sha_file(imports), 'judge_input_sha256': metadata.sha_file(output),
               'judge_input': str(Path(output).resolve()), 'model': record['model'], 'run': record['run'],
               'protocol': 'gpt-as-judge', 'core_pack_sha256': metadata.sha_file(core_pack),
               'core_snapshot_sha256': hashlib.sha256(snapshot).hexdigest(),
               'instruction_sha256': metadata.sha_file(MODULE / 'judge/instructions.txt'),
               'samples': prepared}
    core.put(Path(binding), core.canonical(receipt))
    return {'status': 'PASS', 'judge_samples': len(prepared), 'coverage': dict(Counter(r['status'] for r in indexed.values())),
            'input': str(output), 'binding': str(binding), 'scoring': 'NOT_RUN'}


def sample_key(task, sid):
    # Must match videoeval.models.Sample.key, including its JSON whitespace.
    return hashlib.sha256(json.dumps([task, sid]).encode()).hexdigest()[:24]


def convert(benchmark, imports, judge_run, binding, output):
    _, record, indexed = imported(benchmark, imports)
    bound = metadata.load(binding)
    core.require(bound.get('schema') == 'omni-judge-binding/1'
                 and bound.get('benchmark_sha256') == metadata.sha_file(benchmark)
                 and bound.get('imports_sha256') == metadata.sha_file(imports)
                 and (bound.get('model'), bound.get('run')) == (record['model'], record['run']),
                 'Judge binding differs from selected benchmark/import/model/run')
    expected = unique(bound['samples'], 'task_id')
    expected_input = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n'
                             for row in bound['samples']).encode()
    core.require(hashlib.sha256(expected_input).hexdigest() == bound.get('judge_input_sha256'),
                 'binding sample rows differ from prepared input bytes')
    core.require(set(expected) == {key for key, r in indexed.items() if r['status'] == 'generated'},
                 'Judge input must cover all generated imports')
    judge_run = Path(judge_run)
    manifest = metadata.load(judge_run / 'run.json')
    # Both identifiers describe the same fixed instructions and Core definitions.
    accepted = {'gpt-as-judge', 'core-only'}
    protocol = manifest.get('protocol', {}).get('name')
    core.require(bound.get('protocol') in accepted and protocol in accepted
                 and manifest.get('config', {}).get('protocol') in accepted,
                 'Judge protocol does not match GPT-as-Judge')
    snapshots = manifest.get('snapshots', {})
    core.require(snapshots.get('task-cores.json') == bound['core_snapshot_sha256']
                 and snapshots.get(manifest.get('instruction_file')) == bound['instruction_sha256'],
                 'Judge task pack/instructions differ from the prepared protocol')
    for name in ['task-cores.json', manifest['instruction_file']]:
        core.require(metadata.sha_file(core.safe(judge_run / 'snapshots', name)) == snapshots[name],
                     'Judge snapshot bytes differ from recorded hash')
    database = judge_run / 'state.sqlite'
    core.require(database.is_file(), 'Judge run has no state.sqlite')
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True) as db:
        jobs = db.execute('SELECT key,payload,status,result FROM jobs').fetchall()
    stored = {}
    for key, payload, status, result in jobs:
        payload = json.loads(payload)
        ident = identity(payload, 'task_id')
        core.require(ident in expected and ident not in stored and key == sample_key(*ident),
                     'foreign or duplicate Judge dataset identity')
        reference = expected[ident]
        core.require(all(payload.get(field) == reference.get(field)
                         for field in ['task_id', 'sample_id', 'prompt', 'input', 'target', 'reference', 'output', 'criteria']),
                     'Judge dataset differs from prepared evidence')
        core.require(payload.get('task_name') in (None, reference.get('task_name')), 'unexpected Judge task name override')
        stored[ident] = {'status': status, 'result': json.loads(result) if result else None}
    core.require(set(stored) == set(expected), 'Judge run omitted generated samples')
    results_path = judge_run / 'results.jsonl'
    exported = unique(rows(results_path), 'task_id')
    core.require(set(exported) == set(stored), 'export is incomplete; run videoeval export after completion')
    converted, pending, missing_stage = [], [], []
    for ident, imported_row in indexed.items():
        task, sid = ident
        base = {'task_key': task, 'sample_id': sid, 'model': record['model'], 'run': record['run'],
                'output_sha256': imported_row['output_sha256']}
        if imported_row['status'] != 'generated':
            converted.append(base | {'outcome': imported_row['status']})
            continue
        result, job = exported[ident], stored[ident]
        core.require(result.get('status') == job['status'], 'export status is stale; export again')
        state = result['status']
        if state in {'Pending', 'Running'}:
            pending.append({'task_key': task, 'sample_id': sid, 'judge_status': state})
            continue
        core.require(state in {'Completed', 'Failed'}, 'unrecognized Judge queue status')
        media_path = judge_run / 'samples' / sample_key(task, sid) / 'media.json'
        if media_path.exists():
            staged = [r for r in metadata.load(media_path) if r['role'] == 'output']
            core.require(len(staged) == 1 and staged[0]['sha256'] == imported_row['output_sha256']
                         and staged[0]['bytes'] == imported_row['bytes'], 'Judge scored different output bytes')
        else:
            core.require(state == 'Failed', 'completed judgment lacks staged-media evidence')
            missing_stage.append({'task_key': task, 'sample_id': sid})
        if state == 'Failed':
            core.require(job['result'] is None and result.get('evaluation') is None, 'failed job has a scored result')
            outcome = 'execution_failure'
        else:
            core.require(result.get('protocol') == protocol and isinstance(job['result'], dict)
                         and job['result'].get('evaluation') == result.get('evaluation')
                         and job['result'].get('protocol') == protocol
                         and identity(job['result'], 'task_id') == ident, 'stale or wrong-protocol evaluation')
            decision = result['evaluation']
            if decision.get('state') == 'judged':
                core.require(decision.get('verdict') in {'Pass', 'Fail'}, 'judged result requires Pass or Fail')
                outcome = decision['verdict']
            else:
                core.require(decision.get('state') == 'insufficient_evidence' and decision.get('verdict') is None,
                             'unknown or conflicting Core evaluation state')
                outcome = 'insufficient_evidence'
        converted.append(base | {'outcome': outcome, 'judge_status': state})
    write_jsonl(output, converted)
    receipt = {'status': 'PASS_CONVERSION', 'rows': len(converted),
               'coverage': dict(Counter(r['outcome'] for r in converted)),
               'pending_or_running_unjudged': pending,
               'execution_failures_before_staging': missing_stage,
               'judge_run_id': manifest['run_id'], 'judge_results_sha256': metadata.sha_file(results_path),
               'binding_sha256': metadata.sha_file(binding), 'output_sha256': metadata.sha_file(output),
               'new_judge_calls': 0}
    core.put(Path(str(output) + '.receipt.json'), core.canonical(receipt))
    return receipt


RESULTS = ('import-outputs', 'recompute-core', 'report')


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in RESULTS:
        from omni_data.__main__ import main as results
        return results(argv)
    parser = argparse.ArgumentParser(prog='python benchmark/evaluate.py', description=__doc__,
                                     epilog='Also: ' + ', '.join(RESULTS) + ' (run with --help). New GPT judgments need your own API.')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Prepare a fixed benchmark denominator')
    p.add_argument('--view', choices=['mini', 'full/main', 'full/transfer'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--samples', type=Path); p.add_argument('--release-manifest', type=Path)
    p.add_argument('--common-mini', action='store_true')
    p.add_argument('--task', action='append', help='Explicit task subset; reported separately from a complete benchmark')
    p.add_argument('--profile'); p.add_argument('--release-root', default='s3://omni-reason-1/releases/v1.0.0/')
    p = sub.add_parser('input', help='Bind imported outputs to actual sample evidence')
    for name in ['benchmark', 'imports', 'data-root', 'outputs', 'output', 'binding']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--core-pack', type=Path)
    p = sub.add_parser('convert', help='Convert a finished or partial GPT-as-Judge export with byte identity checks')
    for name in ['benchmark', 'imports', 'judge-run', 'binding', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    args = vars(parser.parse_args(argv)); command = args.pop('command')
    try:
        result = {'prepare': prepare, 'input': make_input, 'convert': convert}[command](**args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
        extra = {'code': exc.code, 'resource': exc.resource, 'help': 'docs/access.md'} if hasattr(exc, 'resource') else {}
        parser.exit(1, json.dumps({'status': 'FAIL', 'error': str(exc), **extra}) + '\n')


if __name__ == '__main__':
    main()
