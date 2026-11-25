"""Configuration, local input binding and inspectable user workflows."""
from pathlib import Path
import html
import json
import shutil
from . import core, metadata, media


def read_inputs(manifest):
    if manifest is None:
        return [], None
    manifest = Path(manifest).resolve()
    data = metadata.load(manifest)
    core.require(isinstance(data, dict) and data.get('schema') == 'omni-user-inputs/1',
                 'input manifest schema must be omni-user-inputs/1')
    records = data.get('records')
    core.require(isinstance(records, list) and records, 'input manifest requires records')
    seen, resolved, identities = set(), [], []
    for row in records:
        core.require(isinstance(row, dict) and set(row) <= {'id', 'input', 'reference', 'source', 'facts'},
                     'unknown input-record field')
        sid = row.get('id')
        core.require(isinstance(sid, str) and sid and sid not in seen, 'duplicate/empty source id')
        seen.add(sid)
        core.require(isinstance(row.get('source'), dict) and
                     all(isinstance(row['source'].get(k), str) and row['source'][k].strip()
                         for k in ['dataset', 'uri', 'asset_origin']), 'declare actual source dataset, uri and asset_origin')
        result, identity = dict(row), dict(row)
        for role in ['input', 'reference']:
            if role not in row:
                core.require(role != 'input', 'input file is required')
                continue
            core.require(isinstance(row[role], str), 'input paths must be strings')
            path = core.safe(manifest.parent, row[role])
            core.require(path.is_file(), f'missing {role} file for source {sid}')
            result[role] = path.resolve()
            identity[role] = {'relative_path': row[role], 'sha256': metadata.sha_file(path),
                              'bytes': path.stat().st_size}
        resolved.append(result); identities.append(identity)
    return resolved, core.digest(core.canonical(identities))


def configuration(path):
    path = Path(path).resolve()
    data = metadata.load(path)
    allowed = {'schema', 'task_file', 'output', 'count', 'seed', 'parameters', 'input_manifest'}
    core.require(isinstance(data, dict) and set(data) <= allowed and data.get('schema') == 'omni-task-config/1',
                 'invalid task configuration schema/fields')
    for key in ['task_file', 'output']:
        core.require(isinstance(data.get(key), str) and data[key].strip(), f'{key} path is required')
    core.require(type(data.get('count', 5)) is int and 1 <= data.get('count', 5) <= 10000, 'invalid count')
    core.require(type(data.get('seed', 0)) is int, 'seed must be an integer')
    core.require(isinstance(data.get('parameters', {}), dict), 'parameters must be an object')
    def resolve(value):
        candidate=Path(value)
        return candidate.resolve() if candidate.is_absolute() else (path.parent/candidate).resolve()
    task_file, output = resolve(data['task_file']), resolve(data['output'])
    core.require(task_file.is_file(), 'task_file not found')
    core.require(data.get('input_manifest') is None or isinstance(data['input_manifest'], str),
                 'input_manifest must be a path string or null')
    manifest = resolve(data['input_manifest']) if data.get('input_manifest') else None
    records, input_identity = read_inputs(manifest)
    core.require(not records or data.get('count',5) <= len(records), 'requested count exceeds declared source records')
    core.require(not output.exists() or output.is_dir(), 'output must be a directory')
    core.require(output != task_file.parent and output not in task_file.parents,
                 'output must not contain the task source or configuration')
    for row in records:
        for role in ['input','reference']:
            if role in row:
                core.require(output != row[role] and output not in row[role].parents,
                             'output must not contain source inputs')
    return {'path':path,'task_file':task_file,'output':output,'count':data.get('count',5),
            'seed':data.get('seed',0),'parameters':data.get('parameters',{}),
            'input_manifest':manifest,'records':records,'input_identity':input_identity}


def plan(config):
    cfg=configuration(config)
    ancestor=cfg['output']
    while not ancestor.exists(): ancestor=ancestor.parent
    tools={name:bool(shutil.which(name)) for name in ['ffmpeg','ffprobe']}
    return {'status':'PLAN_ONLY','task_file':str(cfg['task_file']), 'output':str(cfg['output']),
            'count':cfg['count'],'seed':cfg['seed'],'parameters':cfg['parameters'],
            'source_records':len(cfg['records']), 'input_fingerprint':cfg['input_identity'],
            'tools':tools,'free_disk_bytes':shutil.disk_usage(ancestor).free,
            'output_size_estimate':None,'size_note':'task-dependent; first generate a small sample set',
            'execution':'user task code was not imported or executed; no network/model/API calls',
            'dataset_profile':core.SCHEMA, 'missing_tools':[k for k,v in tools.items() if not v]}


def run(config, resume_incomplete=False, validate_only=False, dry_run=False):
    if dry_run: return plan(config)
    from .__main__ import generate, validate
    cfg=configuration(config)
    media.doctor()
    kwargs={'task_file':cfg['task_file'],'parameters':cfg['parameters'],
            'input_manifest':cfg['input_manifest']}
    if validate_only:
        return validate(cfg['output'], semantic=True, **kwargs)
    return generate(cfg['output'], cfg['count'], cfg['seed'],
                    resume_incomplete=resume_incomplete, **kwargs)


def init_task(output, modality):
    output=Path(output).resolve()
    core.require(modality in {'tv2v','rv2v'}, 'choose tv2v or rv2v')
    core.require(not output.exists(), 'task directory already exists; choose a new directory')
    source=Path(__file__).resolve().parents[2]/'pipelines/templates'/modality
    core.require((source/'task.py').is_file(), 'template missing from this source installation')
    config={'schema':'omni-task-config/1','task_file':'task.py','output':'data','count':5,
            'seed':0,'parameters':{},'input_manifest':None}
    core.put(output/'task.py',(source/'task.py').read_bytes())
    core.put(output/'config.json',core.canonical(config))
    core.put(output/'README.md',('''# My Omni-Reason task

Replace the task definition, transformation and semantic checks together.
Use a new output directory when changing task code, parameters or source inputs.
Run `python3 <checkout>/omni plan config.json`, then `run config.json`.
Use `run config.json --validate-only` and `preview data --output preview`.
For real local inputs, declare an omni-user-inputs/1 manifest and implement
configure(parameters, records). Every record must identify its actual source.
Do not claim the starting demo as your new task or as a frozen paper task.
''').encode())
    return {'status':'CREATED','directory':str(output),'config':str(output/'config.json'),
            'next':'edit task.py and config.json, plan, run, validate, preview, then scale'}


def report(result, output):
    data=metadata.load(result)
    core.require(data.get('status')=='PASS_OFFLINE_CORE_AGGREGATION', 'expected recompute-core report')
    esc=lambda value:html.escape(str(value))
    rows=''.join('<tr><td>'+esc(r['task_key'])+'</td><td>'+esc(r['sample_slots'])+
                 '</td><td>'+esc(r['task_pass'])+'</td><td>'+esc(json.dumps(r['outcomes'],sort_keys=True))+
                 '</td></tr>' for r in data['per_task'])
    page='''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Omni-Reason result inspection</title><style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;color:#172033}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd3df;padding:10px;text-align:left}code{overflow-wrap:anywhere}</style>
<h1>Omni-Reason result inspection</h1>'''
    page+='<p>Model: '+esc(data['model'])+' · Run: '+esc(data['run'])+' · Setting: '+esc(data['setting'])+'</p>'
    page+='<p>Benchmark: '+esc(data.get('benchmark_id','unspecified'))+' · '+esc(data.get('scope','See benchmark manifest for scope'))+'</p>'
    page+='<p>Task passes: <strong>'+esc(data['task_pass'])+' / '+esc(data['task_denominator'])+'</strong></p>'
    page+='<p>Coverage: '+esc(json.dumps(data['coverage'],sort_keys=True))+'</p>'
    page+='<p>Output binding: '+esc(data['output_binding'])+'. This page displays saved judgments; it does not run a model or Judge.</p>'
    page+='<table><tr><th>Task</th><th>Sample slots</th><th>Task pass</th><th>Outcomes</th></tr>'+rows+'</table>'
    page+='<p>Source SHA256: <code>'+metadata.sha_file(result)+'</code></p></html>'
    core.put(Path(output),page.encode())
    return {'status':'PASS','html':str(output),'task_pass':data['task_pass'],
            'task_denominator':data['task_denominator'],'source_sha256':metadata.sha_file(result)}
