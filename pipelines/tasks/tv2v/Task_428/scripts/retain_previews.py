#!/usr/bin/env python3
"""Create-only, exact-version scratch retention of verified preview artifacts."""
from __future__ import annotations
import argparse
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

BUCKET='__OMNI_TV2V_BUCKET__';ROOT='scratch/Task_428/2026-09-11-gateb81/'

def cli(args):
    raw=subprocess.check_output([os.environ.get('TASK428_AWS_BIN','aws'),*args,'--output','json'])
    # Some CLI paginator versions print an empty result for an empty listing.
    # Only listings may normalize to empty; a missing PUT/GET receipt is fatal.
    if not raw.strip():
        if args[:2]==['s3api','list-objects-v2']:return {'Contents':[]}
        raise RuntimeError('Missing AWS object receipt')
    return json.loads(raw)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--discovery',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--record-dir',type=Path,required=True);p.add_argument('--prefix',required=True);a=p.parse_args()
    if not a.prefix.startswith(ROOT) or not a.prefix.endswith('/') or a.prefix==ROOT:raise ValueError('Unexpected scratch prefix')
    if cli(['s3api','list-objects-v2','--region','us-east-2','--bucket',BUCKET,'--prefix',a.prefix]).get('Contents'):raise FileExistsError('Scratch destination is occupied')
    manifest=json.loads((a.prepared/'review-preparation.json').read_text())
    baseline=json.loads(a.baseline.read_text())
    ids=[s['candidate_id'] for s in manifest['samples']]
    if manifest['formal_gate_b'] is not False or len(ids)!=8:raise ValueError('Expected eight previews, not formal Gate evidence')
    if [r['candidate_id'] for r in baseline['results']]!=ids or any(r['status']!='PASS' or r['frames']!=81 for r in baseline['results']):raise ValueError('Missing full unpatched Input proof')
    a.record_dir.mkdir(parents=True,exist_ok=False)
    files=[('review-preparation.json',a.prepared/'review-preparation.json'),('preview.html',a.prepared/'preview.html'),('unpatched-source-audit.json',a.baseline),('discovery.json',a.discovery/'discovery.json'),('complete-decode.json',a.discovery/'complete-decode-v1.json')]
    for s in manifest['samples']:
        d=a.prepared/s['candidate_id']
        for role in ('input','target'):
            if sha(d/(role+'_video.mp4'))!=s['media'][role]['sha256']:raise ValueError('Preview media changed')
        for name in ('input_video.mp4','target_video.mp4','prompt.txt','preview_manifest.json'):files.append((s['candidate_id']+'/'+name,d/name))
    native=a.record_dir/'native-reports.jsonl.gz'
    with gzip.open(native,'xb') as stream:
        discovery=json.loads((a.discovery/'discovery.json').read_text())
        for c in discovery['results']:
            file=a.discovery/c['candidate_id']/'pilot.json'
            if file.exists():stream.write(json.dumps({'candidate_id':c['candidate_id'],'sha256':sha(file),'report':json.loads(file.read_text())},separators=(',',':')).encode()+b'\n')
    files.append(('native-reports.jsonl.gz',native))
    current=cli(['s3api','list-objects-v2','--region','us-east-2','--bucket',BUCKET,'--prefix',ROOT]).get('Contents',[])
    if sum(o['Size'] for o in current)+sum(path.stat().st_size for _,path in files)>2147483648:raise ValueError('Retention cap exceeded')
    records=[];verify=Path(tempfile.mkdtemp(prefix='task428-version-readback-'))
    for ordinal,(name,path) in enumerate(files):
        key=a.prefix+name;expected=sha(path)
        receipt=cli(['s3api','put-object','--region','us-east-2','--bucket',BUCKET,'--key',key,'--body',str(path),'--if-none-match','*','--server-side-encryption','AES256','--tagging','Task=Task_428&Stage=gate-b&Owner=Voskamp099'])
        version=receipt.get('VersionId')
        if not version or version=='null':raise ValueError('Missing object version')
        dest=verify/str(ordinal)
        observed=cli(['s3api','get-object','--region','us-east-2','--bucket',BUCKET,'--key',key,'--version-id',version,str(dest)])
        if observed.get('ServerSideEncryption')!='AES256' or dest.stat().st_size!=path.stat().st_size or sha(dest)!=expected:raise ValueError('Exact-version readback failed')
        records.append({'name':name,'key':key,'version_id':version,'bytes':path.stat().st_size,'sha256':expected,'exact_version_readback':'PASS'})
        print(json.dumps({'uploaded_and_verified':len(records),'total':len(files),'name':name}),flush=True)
    record={'schema':'task428-scratch-retention/1','formal_gate_b':False,'prefix':'s3://'+BUCKET+'/'+a.prefix,'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'object_count':len(records),'total_bytes':sum(r['bytes'] for r in records),'objects':records}
    out=a.record_dir/'retention.json';out.write_text(json.dumps(record,indent=2)+'\n')
    receipt=cli(['s3api','put-object','--region','us-east-2','--bucket',BUCKET,'--key',a.prefix+'retention.json','--body',str(out),'--if-none-match','*','--server-side-encryption','AES256','--tagging','Task=Task_428&Stage=gate-b&Owner=Voskamp099'])
    final_readback=verify/'retention.json'
    cli(['s3api','get-object','--region','us-east-2','--bucket',BUCKET,'--key',a.prefix+'retention.json','--version-id',receipt['VersionId'],str(final_readback)])
    if sha(final_readback)!=sha(out):raise ValueError('Retention manifest version readback failed')
    print(json.dumps({'status':'SCRATCH_RETAINED_NOT_FORMAL_GATE_B','manifest_key':a.prefix+'retention.json','manifest_version_id':receipt['VersionId'],'manifest_sha256':sha(out),'objects':len(records),'bytes':record['total_bytes']}),flush=True)

if __name__=='__main__':main()
