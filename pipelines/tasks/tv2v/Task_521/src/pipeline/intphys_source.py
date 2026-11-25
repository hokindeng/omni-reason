"""Bounded original IntPhys train archive enumeration and source census.

Shared source iterator intended for both census and the subsequent formal builder.
Does not extract paths, write training samples, upload data, or normalize depths.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import io
import json
from pathlib import Path
import re
import resource
import tarfile
import time

import numpy as np
from PIL import Image

ARCHIVES = {
    'train.1.tar.gz': (37016506106, '3428bcf398441a489111528634530212'),
    'train.2.tar.gz': (37111037048, '47dc1c3578e079584f4e3b5b8ab8304b'),
    'train.3.tar.gz': (37146175637, '389782958ad058f7a7e1db2b07748259'),
    'train.4.tar.gz': (37379611745, '7d345eaa3a33d2abc4a75442eefb277a'),
}

def verify_archive(path):
    expected_bytes, expected_md5 = ARCHIVES[path.name]
    if path.stat().st_size != expected_bytes:
        raise ValueError('archive byte count mismatch')
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''):
            md5.update(chunk); sha.update(chunk)
    if md5.hexdigest() != expected_md5:
        raise ValueError('official MD5 mismatch')
    return {'archive':path.name,'bytes':expected_bytes,'md5':md5.hexdigest(),'sha256':sha.hexdigest()}

def scenes(path):
    """Read sequential gzip; retain only the current scene's needed assets."""
    seen=set(); current=None; data={}; size=0
    with tarfile.open(path, mode='r|gz') as archive:
        for member in archive:
            parts=member.name.strip('/').split('/')
            if parts == ['train'] and member.isdir(): continue
            if len(parts)<2 or parts[0]!='train' or not re.fullmatch(r'\d{5}', parts[1]):
                raise ValueError('unexpected source member '+member.name)
            sid=parts[1]
            if sid != current:
                if current is not None: yield current,data
                if sid in seen: raise ValueError('noncontiguous/repeated scene '+sid)
                seen.add(sid);current=sid;data={};size=0
            if member.isdir(): continue
            if not member.isfile(): raise ValueError('non-regular source member')
            relative='/'.join(parts[2:])
            if relative.startswith('masks/'): continue
            if relative!='status.json' and not re.fullmatch(r'(scene/scene|depth/depth)_\d{3}\.png',relative):
                raise ValueError('unexpected retained source member '+relative)
            if relative in data: raise ValueError('duplicate member '+relative)
            size+=member.size
            if member.size>32000000 or size>256000000:
                raise ValueError('scene memory budget exceeded')
            data[relative]=archive.extractfile(member).read()
        if current is not None: yield current,data

def decode(data, kind, index):
    key=f'{kind}/{kind}_{index:03d}.png'
    with Image.open(io.BytesIO(data[key])) as im:
        if im.size != (288,288): raise ValueError('native geometry mismatch')
        if kind=='scene' and im.mode!='RGB': raise ValueError('RGB mode mismatch')
        if kind=='depth' and im.mode not in ('I;16','I;16B','I'): raise ValueError('depth mode mismatch')
        a=np.asarray(im).copy()
    if kind=='depth':
        if a.ndim!=2 or int(a.min())<0 or int(a.max())>65535: raise ValueError('depth value invalid')
        a=(65535-a.astype(np.int32)).astype(np.uint16)
    return a

def inspect_scene(sid,data,archive):
    row={'scene_id':sid,'archive':archive,'source_split':'train','selected_indices':[1,81]}
    reasons=[]
    expected={'status.json'}|{f'{kind}/{kind}_{i:03d}.png' for kind in ['scene','depth'] for i in range(1,101)}
    if set(data)!=expected:
        row.update(accepted=False,reasons=['member_set_mismatch'],missing=sorted(expected-set(data)),extra=sorted(set(data)-expected))
        return row
    status=json.loads(data['status.json'])
    if status.get('header',{}).get('block_name')!='train' or status.get('header',{}).get('is_possible') is not True:
        reasons.append('non_train_or_impossible')
    if len(status.get('frames',[]))!=100: reasons.append('metadata_frame_count')
    rgb_digest=hashlib.sha256();depth_digest=hashlib.sha256()
    unique_rgb=set();unique_depth=set();hist=np.zeros(65536,dtype=np.int64)
    previous=None; changed=[]
    for i in range(1,101):
        rgb=decode(data,'scene',i); depth=decode(data,'depth',i)
        if i<=81:
            rgb_bytes=rgb.tobytes();depth_bytes=depth.astype('<u2').tobytes()
            rgb_digest.update(rgb_bytes);depth_digest.update(depth_bytes)
            unique_rgb.add(hashlib.sha256(rgb_bytes).hexdigest());unique_depth.add(hashlib.sha256(depth_bytes).hexdigest())
            hist+=np.bincount(depth.ravel(),minlength=65536)
            if previous is not None: changed.append(int(np.count_nonzero(np.any(rgb!=previous,axis=2))))
            previous=rgb
    if len(unique_rgb)<2: reasons.append('static_rgb')
    if len(unique_depth)<2: reasons.append('static_depth')
    if hist[65535]==hist.sum(): reasons.append('all_depth_upper_endpoint')
    cdf=np.cumsum(hist)
    quantiles={str(q):int(np.searchsorted(cdf,max(1,int(q/100*int(cdf[-1]))))) for q in [0,1,25,50,75,99,100]}
    objects=set();occluders=set()
    for frame in status.get('frames',[]):
        objects.update(k for k in frame if k.startswith('object_'))
        occluders.update(k for k in frame if k.startswith('occluder_'))
    row.update(accepted=not reasons,reasons=reasons,rgb_sha256=rgb_digest.hexdigest(),depth_mm_sha256=depth_digest.hexdigest(),status_sha256=hashlib.sha256(data['status.json']).hexdigest(),unique_rgb_frames=len(unique_rgb),unique_depth_frames=len(unique_depth),depth_mm_quantiles=quantiles,upper_endpoint_fraction=float(hist[65535]/hist.sum()),changed_pixels_mean=float(np.mean(changed)),objects=len(objects),occluders=len(occluders),decoded_pairs=100)
    return row

def census(path,output,jobs=1):
    if jobs not in (1,2): raise ValueError('census workers must be 1 or 2')
    start=time.time()
    output.mkdir(parents=True,exist_ok=True)
    lock=(output/(path.name+'.lock')).open('a')
    try:
        with (path.parent/'.task521-source.lock').open('a') as source_lock:
            fcntl.flock(source_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            identity=verify_archive(path)
            return _census_locked(path,output,identity,start,jobs)
    finally:
        lock.close()


def _census_locked(path,output,identity,start,jobs):
    target=output/(path.name+'.census.jsonl')
    summary_path=output/(path.name+'.summary.json')
    if summary_path.exists() and not target.exists():
        raise ValueError('orphan census summary must be preserved and investigated')
    if target.exists():
        report=json.loads(summary_path.read_text())
        if any(report[key]!=value for key,value in identity.items()):
            raise ValueError('existing census source identity drift')
        if hashlib.sha256(target.read_bytes()).hexdigest()!=report['census_sha256']:
            raise ValueError('existing census bytes changed')
        rows=[json.loads(line) for line in target.read_text().splitlines()]
        if len(rows)!=report['scenes'] or sum(row['accepted'] for row in rows)!=report['accepted']:
            raise ValueError('existing census totals changed')
        print(json.dumps({'status':'verified-existing-census','census_writes':0,**report}),flush=True)
        return report
    partial=target.with_suffix('.partial')
    previous=partial.read_text().splitlines(keepends=True) if partial.exists() else []
    for line in previous:
        if not line.endswith('\n') or json.dumps(json.loads(line),sort_keys=True)+'\n'!=line:
            raise ValueError('incomplete/corrupt partial row; preserve it and replay to a new census directory')
    accepted=0;count=0
    def inspect(sid,data):
        try: return inspect_scene(sid,data,path.name)
        except (ValueError,KeyError,OSError) as error:
            return {'scene_id':sid,'archive':path.name,'accepted':False,'reasons':['decode_or_schema_failure'],'detail':str(error)}
    def ordered_rows():
        # Parsing remains sequential. At most jobs scenes are decoded concurrently.
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            pending=deque()
            for sid,data in scenes(path):
                pending.append(pool.submit(inspect,sid,data))
                if len(pending)>=jobs: yield pending.popleft().result()
            while pending: yield pending.popleft().result()
    with partial.open('a' if partial.exists() else 'x') as out:
        for row in ordered_rows():
            line=json.dumps(row,sort_keys=True)+'\n'
            if count<len(previous):
                if line!=previous[count]: raise ValueError('partial census differs from sequential source replay')
            else:
                out.write(line);out.flush()
            accepted+=int(row['accepted']);count+=1
            if count%50==0:
                print(json.dumps({'scenes':count,'accepted':accepted,'seconds':time.time()-start,'workers':jobs,'resumed_prefix_rows':len(previous),'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
    if count<len(previous): raise ValueError('partial census exceeds complete source scene count')
    partial.rename(target)
    report={**identity,'scenes':count,'accepted':accepted,'rejected':count-accepted,'seconds':time.time()-start,'workers':jobs,'resumed_prefix_rows':len(previous),'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'census_sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    summary_path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--jobs',type=int,choices=(1,2),default=1)
    args=parser.parse_args();census(args.archive,args.output,args.jobs)
