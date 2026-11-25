import json,subprocess,concurrent.futures,hashlib,collections,sys,time,os,re
from pathlib import Path
from fractions import Fraction
import numpy as np
import rarfile
import argparse
ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);ap.add_argument("--raw-archive",type=Path,required=True);args=ap.parse_args()

R=args.output;R.mkdir(parents=True,exist_ok=True)
archive=args.raw_archive
expected='ca8dfadb4c891cb11316f94d52b6b0ac2a11994e67a0cae227180cd160bd8e55'
hashcheck=hashlib.sha256()
with archive.open('rb') as f:
 for chunk in iter(lambda:f.read(8*1024*1024),b''):hashcheck.update(chunk)
assert hashcheck.hexdigest()==expected
framesroot=R/'extracted'
if not (R/'extract-complete').exists():
 framesroot.mkdir(exist_ok=True)
 # Upstream archive paths are checked before extraction. No links or traversal.
 members=rarfile.RarFile(archive).infolist()
 for m in members:
  p=Path(m.filename)
  assert not p.is_absolute() and '..' not in p.parts
  assert m.is_dir() or (m.is_file() and m.filename.endswith('.avi'))
 subprocess.run(['bsdtar','-xf',str(archive),'-C',str(framesroot)],check=True)
 (R/'extract-complete').write_text(str(len(members)))
videos=sorted(framesroot.rglob('*.avi'));print('VIDEOS',len(videos),flush=True)
assert len(videos)==13320
def audit(p):
 rel=p.relative_to(framesroot).as_posix();d={'source_id':rel}
 try:
  meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_frames','-of','json',str(p)],stderr=subprocess.PIPE,timeout=25))['streams'][0]
  fps=Fraction(meta['avg_frame_rate']);n=round(float(fps)*3);w,h=meta['width'],meta['height'];total=int(meta['nb_frames'])
  d.update(width=w,height=h,fps=float(fps),fps_rational=str(fps),frame_count=n,total_frames=total,start_frame=0)
  if total<n:d['exclusion']='under_three_seconds';return d
  if w%2 or h%2:d['exclusion']='odd_native_geometry';return d
  raw=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(p),'-frames:v',str(n),'-vsync','0','-vf','scale=80:60','-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'],stderr=subprocess.PIPE,timeout=40)
  a=np.frombuffer(raw,dtype=np.uint8).reshape(-1,60,80,3)
  if len(a)!=n:d['exclusion']='short_decode';return d
  f=a.astype(np.float32);gray=f.mean(axis=3);chroma=float((f.max(axis=3)-f.min(axis=3)).mean());motion=float(np.abs(gray[1:]-gray[:-1]).mean());jumps=np.abs(gray[1:]-gray[:-1]).mean(axis=(1,2))
  d['qc']={'mean_intensity':round(float(gray.mean()),3),'contrast':round(float(gray.std()),3),'mean_chroma':round(chroma,3),'mean_frame_change':round(motion,3),'max_frame_change':round(float(jumps.max()),3)}
  if gray.mean()<8 or gray.mean()>247 or gray.std()<8:d['exclusion']='near_blank';return d
  if chroma<3:d['exclusion']='near_monochrome_source';return d
  if motion<0.05:d['exclusion']='near_static_source';return d
  if jumps.max()>70:d['exclusion']='large_frame_discontinuity';return d
  # Task-specific held-out group split, not an assertion of UCF recognition splits.
  group=re.search(r'_g(\d+)_c\d+\.avi$',p.name).group(1)
  groupkey=p.parent.name+'/g'+group
  split_bucket=int(hashlib.sha256(('task592-group-v1/'+groupkey).encode()).hexdigest()[:8],16)%10
  d['split']='test' if split_bucket==0 else 'val' if split_bucket==1 else 'train'
  d['group_id']=groupkey;d['source_member_sha256']=hashlib.sha256(p.read_bytes()).hexdigest();d['accepted']=True
 except Exception as e:d['exclusion']='decode_or_probe_error';d['error']=type(e).__name__+': '+str(e)[:160]
 return d
results=[];start=time.time()
with (R/'census.jsonl').open('w') as f,concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
 for i,d in enumerate(ex.map(audit,videos),1):
  results.append(d);f.write(json.dumps(d,separators=(',',':'))+'\n')
  if i%500==0:print(json.dumps({'checked':i,'accepted':sum(x.get('accepted',False) for x in results),'elapsed_s':round(time.time()-start)}),flush=True);f.flush()
accepted=[d for d in results if d.get('accepted')]
summary={'source_videos':len(results),'accepted_candidates':len(accepted),'duration_policy':'first approximately 3 seconds at native FPS; no overlap','exclusions':dict(collections.Counter(d['exclusion'] for d in results if 'exclusion'in d)),'split_counts':dict(collections.Counter(d['split'] for d in accepted)),'class_count':len(set(Path(d['source_id']).parent.name for d in accepted)),'split_policy':'task592-group-v1: SHA256(class/group) bucket 0 test, 1 val, 2-9 train; not official recognition split','census_sha256':hashlib.sha256((R/'census.jsonl').read_bytes()).hexdigest(),'qc_decode':'first 3 seconds decoded and analyzed at 80x60 for census; formal samples retain native resolution'}
(R/'census-summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
