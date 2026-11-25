#!/usr/bin/env python3
"""Read-only full decode of bounded candidates; never confers semantic PASS."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(1048576),b''):h.update(b)
    return h.hexdigest()

def decode(path):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-show_format','-of','json',str(path)]))
    video=[s for s in info['streams'] if s['codec_type']=='video']
    if len(video)!=1 or len(info['streams'])!=1:raise ValueError('Expected exactly one video stream and no audio')
    s=video[0]
    if (s['width'],s['height'],s['avg_frame_rate'],int(s['nb_read_frames']))!=(512,512,'15/1',81):raise ValueError('Media shape/count/rate mismatch')
    if abs(float(s['duration'])-5.4)>.001:raise ValueError('Incorrect duration')
    pts=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time','-of','json',str(path)]))['frames']
    if len(pts)!=81 or any(abs(float(f['best_effort_timestamp_time'])-i/15)>.00001 for i,f in enumerate(pts)):raise ValueError('Noncontiguous timestamps')
    p=subprocess.Popen(['ffmpeg','-v','error','-threads','1','-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    records=[];size=512*512*3
    try:
        while True:
            raw=p.stdout.read(size)
            if not raw:break
            if len(raw)!=size:raise ValueError('Truncated decoded frame')
            frame=np.frombuffer(raw,np.uint8).reshape(512,512,3)
            luma=frame.astype(np.float32)@np.array([.2126,.7152,.0722])/255
            records.append({'sha256':hashlib.sha256(raw).hexdigest(),'mean_luma':float(luma.mean()),'p95_luma':float(np.percentile(luma,95)),'contrast':float(np.percentile(luma,95)-np.percentile(luma,5))})
        error=p.stderr.read().decode();code=p.wait()
        if code or error:raise ValueError('Full decode failed: '+error)
    finally:
        if p.poll() is None:p.kill();p.wait()
        p.stdout.close();p.stderr.close()
    if len(records)!=81:raise ValueError('Actual full decode is not 81 frames')
    if min(f['mean_luma'] for f in records)<.12 or min(f['p95_luma'] for f in records)<.2 or min(f['contrast'] for f in records)<.02:raise ValueError('Decoded readability failure')
    return {'bytes':path.stat().st_size,'sha256':sha(path),'width':512,'height':512,'fps':15,'num_frames':81,'duration':5.4,'decoded_frames':records}

def audit_job(args):
    root,candidate=args;key=candidate['candidate_id'];directory=Path(root)/key
    try:
        report=json.loads((directory/'pilot.json').read_text())
        if sha(directory/'pilot.json')!=candidate['report_sha256']:raise ValueError('Native report identity changed')
        if [r['frame'] for r in report['records']]!=list(range(report['start'],report['start']+81)):raise ValueError('Native window alignment')
        result={role:decode(directory/(role+'_video.mp4')) for role in ('input','target')}
        if len({f['sha256'] for f in result['input']['decoded_frames']})<20:raise ValueError('Insufficient decoded motion')
        return {'candidate_id':key,'status':'DECODE_VERIFIED','media':result,'native_report_sha256':candidate['report_sha256'],'semantic_status':'NOT_YET_QUALIFIED'}
    except Exception as e:return {'candidate_id':key,'status':'REJECTED','reason':str(e)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,choices=range(1,7),default=6);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    discovery=json.loads((a.root/'discovery.json').read_text())
    candidates=[c for c in discovery['results'] if c['status']=='MACHINE_CANDIDATE'];started=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=[]
        for result in pool.map(audit_job,[(str(a.root),c) for c in candidates]):
            results.append(result);print(json.dumps({'done':len(results),'total':len(candidates),'candidate_id':result['candidate_id'],'status':result['status']}),flush=True)
    record={'schema':'task428-bounded-full-decode/1','formal_gate_b':False,'source_sha256':sha(a.root/'discovery.json'),'count':len(results),'seconds':time.monotonic()-started,'results':results}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in record.items() if k!='results'}),flush=True)

if __name__=='__main__':main()
