"""Independent create-only cloud archive; publishes success after full GET SHA."""
import argparse
import json
import os
from pathlib import Path
import tarfile
import time
from .common import ROOT,code_identity,read,sha,write_json
from .transport import ParallelArchive


def recovery_context(run,out,step):
    """Freeze code, small inputs, data view/plan and diagnostics up to this step.

    Pretrained model assets and the latent corpus stay external; their original
    locations and asset hashes are recorded. Model/Adam shards are uploaded
    separately. Paths inside the archive are relative and extraction is explicit.
    """
    target=out/'recovery-context.tar.gz'
    if target.exists():return target
    bundle=read(run/'bundle.json')
    if bundle['code']!=code_identity():
        raise ValueError('Code changed since preparation; cannot package a false recovery context')
    deadline=time.monotonic()+600
    while step>0 and (not (run/'progress.json').exists() or read(run/'progress.json')['step']<step):
        if time.monotonic()>deadline:raise TimeoutError('Checkpoint attempt log not yet published')
        time.sleep(2)
    diagnostics=out/'diagnostics';diagnostics.mkdir(exist_ok=True)
    for source in sorted((run/'sessions').glob('*/rank-*.jsonl')):
        dest=diagnostics/(source.parent.name+'-'+source.name)
        if dest.exists():continue
        with source.open(encoding='utf-8') as src,dest.open('x',encoding='utf-8') as dst:
            for line in src:
                # A writer may have an unfinished trailing line; it belongs to
                # a later live event and must not enter this frozen snapshot.
                if not line.endswith('\n'):break
                item=json.loads(line);stamp=item.get('step',item.get('model_completed_attempts',0))
                if stamp>step:break
                dst.write(line)
                if item['event']=='attempt' and stamp==step:break
    entries=[(run/'bundle.json','run/bundle.json')]
    restore_map=[];external={}
    for name,record in bundle['inputs'].items():
        path=Path(record['path'])
        if name in ('base_weights','init_weights'):
            external[name]=record;continue
        archive_name='inputs/'+name+'/'+path.name
        entries.append((path,archive_name));restore_map.append(dict(archive=archive_name,path=str(path),sha256=record['sha256']))
    if 'prepared_manifest' in bundle['inputs']:
        proof=read(bundle['inputs']['prepared_manifest']['path'])
        for name in ('view','index'):
            path=Path(proof['binding'][name]['path']);archive_name='manifest/'+path.name
            entries.append((path,archive_name));restore_map.append(dict(archive=archive_name,path=str(path),sha256=proof['binding'][name]['sha256']))
    if 'allocation' in bundle['inputs']:
        plan_path=Path(bundle['inputs']['allocation']['path']);plan=read(plan_path)
        for name,record in plan['files'].items():
            path=plan_path.parent/name;archive_name='allocation/'+name
            entries.append((path,archive_name));restore_map.append(dict(archive=archive_name,path=str(path),sha256=record['sha256']))
    write_json(out/'restore-map.json',dict(files=restore_map,external_assets=external,
        note='Restore original absolute paths on the data host, then run python -m trainbase.recovery --run RUN --checkpoint FULL_STATE. Latent corpus and frozen base weights are external.'))
    entries.append((out/'restore-map.json','restore-map.json'))
    for directory in ('trainbase','vendor','provenance','configs','docs'):
        for path in sorted((ROOT/directory).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                entries.append((path,'source/'+path.relative_to(ROOT).as_posix()))
    if (ROOT/'README.md').exists():entries.append((ROOT/'README.md','source/README.md'))
    entries.extend((path,'diagnostics/'+path.name) for path in diagnostics.glob('*.jsonl'))
    with tarfile.open(target.with_suffix('.tmp'),'w:gz',compresslevel=1) as archive:
        for path,name in entries:
            archive.add(path,arcname=name,recursive=False)
    os.rename(target.with_suffix('.tmp'),target)
    return target


def archive_checkpoint(run,folder,bucket,prefix,region,network_workers=8,file_workers=4,client=None):
    import boto3
    from botocore.config import Config
    run=Path(run).resolve();folder=Path(folder).resolve();complete=read(folder/'complete.json')
    if complete['binding']!={'bundle_sha256':sha(run/'bundle.json')}:
        raise ValueError('Checkpoint run binding mismatch')
    step=complete['step'];kind=complete['kind']
    suffix='-unsafe' if complete.get('resume_allowed') is False else ''
    cloud=prefix+f'{kind}/step-{step:09d}{suffix}/'
    sources=[]
    if kind=='full':
        if len(complete['ranks'])!=complete['world_size']:
            raise ValueError('Incomplete rank manifest')
        for rank,record in enumerate(complete['ranks']):
            if record['rank']!=rank:raise ValueError('Rank manifest out of order')
            sources.append((folder/record['file'],'state/'+record['file'],record))
        if complete['weights']:
            weight=complete['weights']
            sources.append((run/'weights'/f'step-{step:09d}'/weight['file'],'weights/'+weight['file'],weight))
    elif kind=='weights':
        sources.append((folder/complete['file'],complete['file'],complete))
    else:raise ValueError('Unknown checkpoint kind')
    for path,_,record in sources:
        if path.stat().st_size!=record['bytes'] or sha(path)!=record['sha256']:
            raise ValueError('Checkpoint changed before archive: '+str(path))
    sources.extend([(folder/'complete.json','complete.json',None),(run/'bundle.json','bundle.json',None)])
    out=run/'receipts'/f'{kind}-{step:09d}{suffix}';out.mkdir(parents=True,exist_ok=True)
    receipt_path=out/'upload-verified.json'
    if (out/'cloud-complete.json').exists():return read(out/'cloud-complete.json')
    context=recovery_context(run,out,step)
    sources.append((context,'recovery-context.tar.gz',None))
    transport=ParallelArchive(client or boto3.client('s3',region_name=region,config=Config(max_pool_connections=network_workers)),
        bucket,prefix,network_workers=network_workers,file_workers=file_workers,
        progress=lambda value:write_json(out/'progress.json',value,replace=True))
    try:
        objects=transport.files([(path,cloud+relative) for path,relative,_ in sources])
        bykey={x['key']:x for x in objects}
        for _,relative,record in sources:
            if record and bykey[cloud+relative]['sha256']!=record['sha256']:
                raise ValueError('Archived state hash differs from local receipt')
        receipt=dict(status='CLOUD_FULL_SHA_READBACK_PASS',kind=kind,step=step,objects=objects,
                     full_get_sha256=True,binding=complete['binding'])
        if receipt_path.exists():
            if read(receipt_path)!=receipt:raise ValueError('Existing archive receipt differs')
        else:write_json(receipt_path,receipt)
        uploaded=transport.file(receipt_path,cloud+'upload-verified.json')
        final=dict(status=receipt['status'],receipt=uploaded,cloud_prefix=f's3://{bucket}/'+cloud)
        write_json(out/'cloud-complete.json',final)
        return final
    finally:transport.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--checkpoint')
    p.add_argument('--bucket',required=True);p.add_argument('--prefix',required=True);p.add_argument('--region',required=True)
    p.add_argument('--network-workers',type=int,default=8);p.add_argument('--file-workers',type=int,default=4)
    p.add_argument('--watch',action='store_true');p.add_argument('--poll',type=float,default=30)
    a=p.parse_args();run=Path(a.run)
    if not a.watch and not a.checkpoint:p.error('Use --checkpoint or --watch')
    while True:
        if a.checkpoint:
            folders=[Path(a.checkpoint)]
        else:
            full=[p.parent for p in run.glob('full-state/*/complete.json')]
            covered={read(p/'complete.json')['step'] for p in full if read(p/'complete.json')['weights']}
            folders=sorted(full+[p.parent for p in run.glob('weights/*/complete.json') if read(p)['step'] not in covered])
        for folder in folders:
            archive_checkpoint(run,folder,a.bucket,a.prefix,a.region,a.network_workers,a.file_workers)
        if not a.watch:break
        time.sleep(a.poll)


if __name__=='__main__':main()

