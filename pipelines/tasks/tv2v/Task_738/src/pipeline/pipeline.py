"""Frame-aligned text-video deblocking pairs; never consumes OCR answers."""
import json, os, pathlib, subprocess, tempfile, sys, platform
from importlib.metadata import version as package_version
from urllib.parse import urlparse, parse_qs
from .config import *
from .source import probe, sha
from .normalization import normalize, POLICY
from core.base import resolve_clean_commit, compute_sample_fingerprint, validate_metadata
FILES={'input_video.mp4','target_video.mp4','prompt.txt','metadata.json'}

def source_file(row,cache):
    p=pathlib.Path(cache)/(row['id']+'.mp4');obj=row['object']
    if not p.exists():
        import boto3
        u=urlparse(obj['uri']);v=parse_qs(u.query)['versionId'][0];p.parent.mkdir(parents=True,exist_ok=True)
        data=boto3.client('s3').get_object(Bucket=u.netloc,Key=u.path.lstrip('/'),VersionId=v)['Body']
        tmp=p.with_suffix('.part')
        with tmp.open('wb') as f:
            for chunk in iter(lambda:data.read(1024*1024),b''):f.write(chunk)
        os.replace(tmp,p)
    if sha(p)!=obj['sha256']:raise ValueError('Raw SHA mismatch')
    return p

def media(p,role):
    m=probe(p)
    return {k:v for k,v in [('file',role+'_video.mp4'),('width',m['width']),('height',m['height']),('fps',m['fps']),('num_frames',m['num_frames'])]}

def validate_sample(d,row,commit,receipt=None):
    if {p.name for p in d.iterdir()}!=FILES or any(p.stat().st_size==0 for p in d.iterdir()):raise ValueError('four-file contract')
    m=json.loads((d/'metadata.json').read_text());validate_metadata(m,sample_id=d.name,expected_commit=commit,require_1_2=True)
    if m['source']['uri']!=row['object']['uri'] or m['source']['sample_id']!=row['id']:raise ValueError('source mismatch')
    if (d/'prompt.txt').read_text()!=PROMPT:raise ValueError('prompt mismatch')
    for role in ['input','target']:
        if m['media'][role]!=media(d/(role+'_video.mp4'),role):raise ValueError('media metadata mismatch')
    i=m['media']['input'];t=m['media']['target']
    if any(i[k]!=t[k] for k in ['width','height','fps','num_frames']):raise ValueError('pair alignment mismatch')
    if any(t[k]!=row['media'][k] for k in ['width','height','fps','num_frames']):raise ValueError('source alignment mismatch')
    if sha(d/'target_video.mp4')!=row['pairability']['target_sha256']:raise ValueError('Target differs from frozen normalization QC')
    if sha(d/'input_video.mp4')==sha(d/'target_video.mp4'):raise ValueError('identity pair')
    if receipt and any(sha(d/k)!=v for k,v in receipt.items()):raise ValueError('resume hash mismatch')
    return {p.name:sha(p) for p in sorted(d.iterdir())}

def generate(inventory,cache,output,num_samples=None,ids=None):
    if num_samples is not None and num_samples<1:raise ValueError('--num-samples must be positive')
    commit=resolve_clean_commit(ROOT.parents[2])
    if platform.system()!='Linux' or sys.version_info[:2]!=(3,12):raise ValueError('formal generation requires pinned Ubuntu/Python3.12 environment')
    if not subprocess.check_output(['ffmpeg','-version'],text=True).startswith('ffmpeg version 6.1.1-3ubuntu5 '):raise ValueError('FFmpeg version differs from pinned recipe')
    for spec in (ROOT/'requirements.lock.txt').read_text().splitlines():
        name,expected=spec.split('==')
        if package_version(name)!=expected:raise ValueError('dependency lock mismatch: '+name)
    inventory=json.loads(pathlib.Path(inventory).read_text())
    rows=sorted([r for r in inventory['rows'] if r['status']=='eligible'],key=lambda r:int(r['id']))
    if any(not r.get('pairability',{}).get('pass') or r['pairability'].get('policy')!=POLICY for r in rows):raise ValueError('source inventory lacks complete pairability verification')
    if ids:
        wanted=set(ids)
        if len(wanted)!=len(ids):raise ValueError('duplicate selection ID')
        rows=[r for r in rows if r['id'] in wanted]
        if len(rows)!=len(wanted):raise ValueError('unavailable selection ID')
    rows=rows[:num_samples];out=pathlib.Path(output);out.mkdir(parents=True,exist_ok=True)
    journal=out.parent/(out.name+'-receipts');journal.mkdir(exist_ok=True);results=[]
    for row in rows:
        sid=f'{TASK_ID}_{TASK_NAME}_{int(row["id"]):06d}';d=out/sid;j=journal/(sid+'.json')
        if d.exists():
            if not j.exists():raise ValueError('existing sample lacks committed receipt; refusing overwrite')
            hashes=validate_sample(d,row,commit,json.loads(j.read_text()));action='skipped-valid'
        else:
            src=source_file(row,cache)
            # Temp directory outside output; crash never leaves a plausible complete sample.
            with tempfile.TemporaryDirectory(prefix=sid+'-',dir=out.parent) as td:
                tmp=pathlib.Path(td)
                normalize(src,tmp/'target_video.mp4')
                subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','2','-i',str(tmp/'target_video.mp4'),'-map','0:v:0','-an','-map_metadata','-1','-c:v','libx264','-crf',str(CRF),'-preset','medium','-pix_fmt','yuv420p','-threads','2','-fps_mode','passthrough','-enc_time_base','-1','-movflags','+faststart',str(tmp/'input_video.mp4')],check=True)
                m={'schema_version':'1.2','sample_id':sid,'task':{'id':TASK_ID,'name':TASK_NAME,'modality':'v2v'},'source':{'dataset':'MME-VideoOCR','split':row['split'],'sample_id':row['id'],'uri':row['object']['uri']},'media':{role:media(tmp/(role+'_video.mp4'),role) for role in ['input','target']},'pipeline':{'name':PIPELINE_NAME,'version':VERSION,'commit':commit},'optional':{'source_sha256':row['object']['sha256'],'source_bytes':row['object']['size_bytes'],'source_tasks':row['tasks'],'duplicate_group':row['duplicate_group']},'identity':{}}
                m['identity']={'sample_fingerprint':compute_sample_fingerprint(m)};validate_metadata(m,expected_commit=commit,require_1_2=True)
                (tmp/'metadata.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');(tmp/'prompt.txt').write_text(PROMPT)
                # Validation with canonical directory name before atomic rename.
                staged=tmp/sid;staged.mkdir()
                for name in FILES:os.replace(tmp/name,staged/name)
                hashes=validate_sample(staged,row,commit);j.write_text(json.dumps(hashes,indent=2)+'\n');os.rename(staged,d)
            action='generated'
        result={'sample_id':sid,'source_id':row['id'],'action':action,'hashes':hashes};results.append(result);print(json.dumps(result),flush=True)
    return results
