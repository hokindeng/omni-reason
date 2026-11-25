"""CLI for local task generation, structural/semantic checks, preview and export."""
from pathlib import Path
import argparse
import base64
import html
import importlib.util
import io
import json
import tarfile
import sys
from . import core, examples, media, metadata, delivery, evaluation, workflow


def load_task(example=None, task_file=None, parameters=None, input_manifest=None):
    if task_file:
        task_file = Path(task_file).resolve()
        spec = importlib.util.spec_from_file_location('user_omni_task', task_file)
        module = importlib.util.module_from_spec(spec)
        exec(compile(task_file.read_bytes(), str(task_file), 'exec'), module.__dict__)
        records, input_identity = workflow.read_inputs(input_manifest)
        if hasattr(module, 'configure'):
            module.configure(parameters or {}, records)
        else:
            core.require(not parameters and not records, 'task module needs configure(parameters, records)')
        task, build, check = module.TASK, module.build_sample, module.check_semantics
        if records:
            original_build = build
            def build(index, seed):
                core.require(1 <= index <= len(records), 'sample ordinal exceeds declared input records')
                record = records[index - 1]
                value = original_build(index, seed)
                source_fields = {'source_dataset': record['source']['dataset'],
                                 'source_sample_id': record['id'],
                                 'source_uri': record['source']['uri'],
                                 'asset_origin': record['source']['asset_origin']}
                core.require(all(value.get(k) == v for k, v in source_fields.items()),
                             'task must preserve declared source_dataset/source_sample_id/source_uri/asset_origin')
                return value
        extra = task_file.read_bytes()
    else:
        core.require(example in {'tv2v', 'rv2v'}, 'choose --example or your --task-file')
        task = examples.TV_TASK if example == 'tv2v' else examples.RV_TASK
        build = lambda index, seed: examples.build(example, index, seed)
        check = examples.semantic_check
        extra = b''
        input_identity = None
        core.require(not parameters and not input_manifest, 'custom settings require a task file')
    core.validate_task(task)
    source = {p.name: core.digest(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))}
    source['parameters'] = parameters or {}
    source['inputs_sha256'] = input_identity
    source['user_task_sha256'] = core.digest(extra) if extra else None
    return task, build, check, core.digest(core.canonical(source))


def index_rows(root, records):
    result = []
    for path, md in records:
        prefix = path.relative_to(root).as_posix()
        result.append({'sample_id': md['sample_id'], 'task': md['task'],
                       'input': prefix + '/input_video.mp4', 'target': prefix + '/target_video.mp4',
                       'prompt': prefix + '/prompt.txt', 'metadata': prefix + '/metadata.json',
                       'reference': [prefix + '/' + a['path'] for a in md.get('reference', {}).get('assets', [])],
                       'sample_fingerprint': md['identity']['sample_fingerprint']})
    return result


def generate(output, count, seed, example=None, task_file=None, resume_incomplete=False, parameters=None, input_manifest=None):
    task, build, check, source = load_task(example, task_file, parameters, input_manifest)
    core.require(1 <= count <= 10000, 'count must be between 1 and 10000; scale after reviewing small samples')
    output = Path(output).resolve()
    environment = media.doctor()
    configuration = {'seed': seed, 'source_sha256': source, 'ffmpeg': environment['ffmpeg']}
    definition = {'schema_version': core.SCHEMA, 'task': task, 'configuration': configuration,
                  'reproducibility': 'deterministic identity/order; byte reproducibility measured only within a pinned environment'}
    if output.exists() and not (output / 'dataset.json').exists():
        core.require(not any(output.iterdir()), 'output is not an empty or recognized dataset directory')
    core.put(output / 'dataset.json', core.canonical(definition))
    core.safe(output, 'samples').mkdir(exist_ok=True)
    existing = list((output / 'samples').iterdir())
    expected_names = {core.sample_id(task, i) for i in range(1, count + 1)}
    core.require(all(p.name in expected_names for p in existing), 'requested count would exclude existing samples')
    created, skipped, recovered = 0, 0, 0
    for ordinal in range(1, count + 1):
        path = output / 'samples' / core.sample_id(task, ordinal)
        core.require(not path.is_symlink(), 'sample directory cannot be a symlink')
        if (path / 'metadata.json').exists():
            try:
                md = core.validate_sample(path, task, configuration)
            except ValueError:
                core.require(resume_incomplete, 'existing sample failed validation; use --resume-incomplete only to restore missing files')
                md = core.writer(path, task, ordinal, build(ordinal, seed), configuration)
                recovered += 1
            else:
                skipped += 1
        else:
            partial = path.exists()
            core.require(not partial or resume_incomplete, 'partial sample exists; rerun with --resume-incomplete to compare and fill missing files')
            md = core.writer(path, task, ordinal, build(ordinal, seed), configuration)
            recovered += int(partial)
            created += int(not partial)
        failures = check(path, md)
        core.require(not failures, f'semantic checks failed: {failures}')
    _, records = core.samples(output, check_index=False)
    # The index is derived state; canonical sample files above are never overwritten.
    text = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in index_rows(output, records))
    (output / 'index.jsonl').write_text(text)
    return {'status': 'PASS', 'samples': len(records), 'created': created, 'skipped': skipped, 'recovered': recovered,
            'structural': 'PASS', 'semantic': 'PASS', 'output': str(output)}


def validate(root, semantic=False, example=None, task_file=None, parameters=None, input_manifest=None):
    definition, records = core.samples(root)
    if semantic:
        task, _, checker, source = load_task(example, task_file, parameters, input_manifest)
        core.require(task == definition['task'], 'semantic checker belongs to a different task')
        core.require(source == definition['configuration']['source_sha256'], 'semantic checker source differs from generation')
        for path, md in records:
            failures = checker(path, md)
            core.require(not failures, f'{path.name}: {failures}')
    return {'status': 'PASS', 'samples': len(records), 'structural': 'PASS', 'semantic': 'PASS' if semantic else 'NOT_RUN'}


def preview(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    definition, records = core.samples(root)
    body = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
            '<title>Omni-Reason local sample review</title><style>body{font:16px system-ui;background:#f5f6f8;color:#172033;margin:32px auto;max-width:1100px;padding:0 20px}article{background:white;padding:24px;border-radius:12px;margin:20px 0}section{display:flex;gap:20px;flex-wrap:wrap}figure{margin:0;flex:1;min-width:220px}video,img{width:100%;image-rendering:auto;background:#121822}figcaption{font-weight:600;margin:8px 0}code{overflow-wrap:anywhere}p{line-height:1.55}</style>',
            '<h1>Local sample review</h1><p>Input → instruction (+ Reference for RV2V) → Target. Structural checks passed. Human media review is not recorded by opening this page.</p>']
    contact_rows = []
    for path, md in records:
        body.append('<article><h2>' + html.escape(md['sample_id']) + '</h2><p>' + html.escape((path / 'prompt.txt').read_text()) + '</p><section>')
        assets = [('Input', 'input_video.mp4', 'video/mp4', md['media']['input']),
                  *[('Reference', a['path'], a['mime_type'], a['properties']) for a in md.get('reference', {}).get('assets', [])],
                  ('Target', 'target_video.mp4', 'video/mp4', md['media']['target'])]
        strips = []
        for label, rel, mime, properties in assets:
            uri = 'data:' + mime + ';base64,' + base64.b64encode((path / rel).read_bytes()).decode()
            tag = f'<video controls muted loop preload="metadata" src="{uri}"></video>' if mime.startswith('video/') else f'<img alt="Reference" src="{uri}">'
            body.append('<figure><figcaption>' + label + '</figcaption>' + tag + '</figure>')
            frames = media.decode(path / rel, examples.WIDTH, examples.HEIGHT) if properties.get('width') == examples.WIDTH and properties.get('height') == examples.HEIGHT else []
            if frames:
                strips.extend([frames[i] for i in [0, len(frames) // 2, len(frames) - 1]])
        body.append('</section><p><code>Fingerprint: ' + md['identity']['sample_fingerprint'] + '</code></p></article>')
        if strips:
            contact_rows.append(strips)
    body.append('</html>')
    core.put(output / 'index.html', ''.join(body).encode())
    if contact_rows:
        cols = max(map(len, contact_rows)); w, h = examples.WIDTH, examples.HEIGHT
        canvas = bytearray(bytes((240, 242, 246)) * (w * cols * h * len(contact_rows)))
        for row, frames in enumerate(contact_rows):
            for col, frame in enumerate(frames):
                for y in range(h):
                    start = ((row * h + y) * w * cols + col * w) * 3
                    canvas[start:start + w * 3] = frame[y * w * 3:(y + 1) * w * 3]
        core.put(output / 'contact-sheet.png', media.png(bytes(canvas), w * cols, h * len(contact_rows)))
    return {'status': 'PASS', 'samples': len(records), 'html': str(output / 'index.html'), 'human_review': 'NOT_RECORDED'}


def export(root, output, fmt):
    root, output = Path(root).resolve(), Path(output)
    _, records = core.samples(root)
    rows = index_rows(root, records)
    if fmt == 'jsonl':
        raw = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows).encode()
    else:
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode='w') as archive:
            files = [('dataset.json', (root / 'dataset.json').read_bytes()),
                     ('index.jsonl', ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows).encode())]
            for path, md in records:
                files += [(f'samples/{path.name}/{rel}', (path / rel).read_bytes()) for rel in sorted([*md['assets'], 'metadata.json'])]
            for name, data in files:
                info = tarfile.TarInfo(name); info.size = len(data); info.mtime = 0; info.mode = 0o644
                archive.addfile(info, io.BytesIO(data))
        raw = stream.getvalue()
    core.put(output, raw)
    return {'status': 'PASS', 'format': fmt, 'samples': len(rows), 'bytes': len(raw), 'sha256': core.digest(raw)}


def argument_parser():
    parser = argparse.ArgumentParser(prog='python toolkit/run.py', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    listing = sub.add_parser('outputs', help='Browse recorded model outputs without downloading media; needs AWS permission')
    selected = sub.add_parser('download-outputs', help='Select recorded outputs; preview by default, --execute downloads; needs AWS permission')
    for cmd in (listing, selected):
        cmd.add_argument('--model', action='append', help='Model; repeat to compare models')
        cmd.add_argument('--split', choices=['mini', 'full/main', 'full/transfer'], default='mini')
        cmd.add_argument('--profile'); cmd.add_argument('--release-root', default='s3://omni-reason-1/releases/v1.0.0/')
    listing.add_argument('--search'); listing.add_argument('--modality', choices=['tv2v', 'rv2v'])
    task_scope = selected.add_mutually_exclusive_group(required=True)
    task_scope.add_argument('--task', action='append'); task_scope.add_argument('--all-tasks', action='store_true')
    selected.add_argument('--output', type=Path, required=True)
    selected.add_argument('--max-bytes', type=int, default=1_000_000_000)
    selected.add_argument('--execute', action='store_true')
    sub.add_parser('doctor', help='Check local dependencies without downloading media')
    read = sub.add_parser('read-sample', help='Read and validate a downloaded sample')
    read.add_argument('path', type=Path); read.add_argument('--expected-commit')
    selection = read.add_mutually_exclusive_group()
    selection.add_argument('--first', action='store_true', help='Read the first sample under a data directory')
    selection.add_argument('--task', help='Read the first sample matching a full task key, e.g. tv2v:Task_14')
    init = sub.add_parser('init-task'); init.add_argument('--output', type=Path, required=True); init.add_argument('--modality', choices=['tv2v','rv2v'], required=True)
    plan = sub.add_parser('plan'); plan.add_argument('config', type=Path)
    run = sub.add_parser('run'); run.add_argument('config', type=Path)
    run.add_argument('--dry-run', action='store_true'); run.add_argument('--resume-incomplete', action='store_true'); run.add_argument('--validate-only', action='store_true')
    report = sub.add_parser('report'); report.add_argument('result', type=Path); report.add_argument('--output', type=Path, required=True)
    gen = sub.add_parser('generate'); gen.add_argument('--output', type=Path, required=True)
    gen.add_argument('--count', type=int, default=5); gen.add_argument('--seed', type=int, default=0)
    gen.add_argument('--resume-incomplete', action='store_true')
    val = sub.add_parser('validate'); val.add_argument('root', type=Path); val.add_argument('--semantic', action='store_true')
    for command in [gen, val]:
        group = command.add_mutually_exclusive_group()
        group.add_argument('--example', choices=['tv2v', 'rv2v']); group.add_argument('--task-file', type=Path)
    pre = sub.add_parser('preview'); pre.add_argument('root', type=Path); pre.add_argument('--output', type=Path, required=True)
    ins = sub.add_parser('inspect'); ins.add_argument('root', type=Path); ins.add_argument('--limit', type=int, default=5)
    exp = sub.add_parser('export'); exp.add_argument('root', type=Path); exp.add_argument('--output', type=Path, required=True); exp.add_argument('--format', choices=['jsonl', 'tar'], default='jsonl')
    copy = sub.add_parser('copy-sample', help='Copy sample without changing historical metadata bytes')
    copy.add_argument('source', type=Path); copy.add_argument('--output', type=Path, required=True)
    write = sub.add_parser('write-metadata', help='Write new formal metadata from a clean production revision')
    write.add_argument('draft', type=Path); write.add_argument('--output', type=Path, required=True)
    write.add_argument('--production-repo', type=Path, required=True)
    idx = sub.add_parser('download-index'); idx.add_argument('root', type=Path)
    idx.add_argument('--output', type=Path, required=True)
    fetch = sub.add_parser('fetch'); fetch.add_argument('manifest', type=Path)
    fetch.add_argument('--output', type=Path, required=True); fetch.add_argument('--max-bytes', type=int, default=100_000_000)
    fetch.add_argument('--dry-run', action='store_true'); fetch.add_argument('--profile')
    fetch.add_argument('--include-conditional', action='store_true'); fetch.add_argument('--allow-local-http', action='store_true')
    prep = sub.add_parser('prepare-eval'); prep.add_argument('root', type=Path)
    prep.add_argument('--output', type=Path, required=True); prep.add_argument('--setting', choices=['full', 'mini'], default='full')
    imp = sub.add_parser('import-outputs'); imp.add_argument('benchmark_path', type=Path)
    imp.add_argument('--directory', type=Path, required=True); imp.add_argument('--output', type=Path, required=True)
    imp.add_argument('--model', required=True); imp.add_argument('--run', required=True); imp.add_argument('--status-file', type=Path)
    rec = sub.add_parser('recompute-core'); rec.add_argument('benchmark_path', type=Path)
    rec.add_argument('--judgments', type=Path, required=True); rec.add_argument('--output', type=Path, required=True)
    rec.add_argument('--imports', type=Path); rec.add_argument('--model'); rec.add_argument('--run')
    return parser


def main(argv=None):
    args = vars(argument_parser().parse_args(argv)); command = args.pop('command')
    try:
        if command == 'doctor': result = media.doctor()
        elif command in {'outputs', 'download-outputs'}:
            from . import inference
            result = (inference.tasks if command == 'outputs' else inference.download)(**args)
        elif command == 'init-task': result = workflow.init_task(**args)
        elif command == 'plan': result = workflow.plan(**args)
        elif command == 'run': result = workflow.run(**args)
        elif command == 'report': result = workflow.report(**args)
        elif command == 'generate': result = generate(**args)
        elif command == 'validate': result = validate(**args)
        elif command == 'preview': result = preview(**args)
        elif command == 'export': result = export(args['root'], args['output'], args['format'])
        elif command == 'read-sample': result = metadata.read_sample(**args)
        elif command == 'copy-sample': result = metadata.copy_sample(**args)
        elif command == 'write-metadata': result = metadata.write_metadata(**args)
        elif command == 'download-index': result = delivery.download_index(**args)
        elif command == 'fetch': result = delivery.fetch(**args)
        elif command == 'prepare-eval': result = evaluation.prepare(**args)
        elif command == 'import-outputs': result = evaluation.import_outputs(**args)
        elif command == 'recompute-core': result = evaluation.recompute(**args)
        else:
            definition, records = core.samples(args['root'])
            result = {'task': definition['task'], 'samples': len(records), 'records': index_rows(args['root'], records)[:args['limit']]}
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        extra = {'code': exc.code, 'resource': exc.resource, 'help': 'docs/access.md'} if hasattr(exc, 'resource') else {}
        print(json.dumps({'status': 'FAIL', 'error': str(exc), **extra}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2)


if __name__ == '__main__':
    main()
