"""Task548: deterministic RGB-to-grayscale data units from version-pinned FineVideo."""
from __future__ import annotations
import argparse,fcntl,gzip,hashlib,json,math,os,subprocess,tempfile
from fractions import Fraction
from pathlib import Path
import boto3
import numpy as np
from core.base import compute_sample_fingerprint,validate_metadata
ROOT=Path(__file__).resolve().parents[2]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def split_for(source_id):
 v=int(hashlib.sha256(('task548-source-split-v1:'+source_id).encode()).hexdigest()[:8],16)%100
 return 'train' if v<80 else 'val' if v<90 else 'test'
def gray(rgb):
 a=rgb.astype(np.uint32)
 g=((299*a[...,0]+587*a[...,1]+114*a[...,2]+500)//1000).astype(np.uint8)
 return np.repeat(g[...,None],3,axis=-1)
def frame_window(start_seconds,duration_seconds,fps):
 fps=Fraction(fps);start=math.ceil(Fraction(start_seconds)*fps);end=math.ceil(Fraction(start_seconds+duration_seconds)*fps)
 return start,end-start

def inspect(path,count=False):
 cmd=['ffprobe','-v','error']+(['-count_frames'] if count else [])+['-show_streams','-show_format','-of','json',str(path)]
 d=json.loads(subprocess.check_output(cmd));v=next(s for s in d['streams'] if s['codec_type']=='video');fps=Fraction(v['avg_frame_rate'])
 if fps<=0 or not 1<=float(fps)<=120 or v['width']%2 or v['height']%2:raise ValueError('Unsupported native geometry or FPS')
 n=int(v.get('nb_read_frames') or v.get('nb_frames') or 0)
 return {'width':v['width'],'height':v['height'],'fps':float(fps),'num_frames':n},str(fps),d

def check_timestamps(pts,timebase,fps):
 if not pts:raise ValueError('Missing native frame timestamps')
 timebase=Fraction(timebase);fps=Fraction(fps)
 if any(b<=a for a,b in zip(pts,pts[1:])):raise ValueError('Non-increasing native timestamps')
 error=max(abs(Fraction(p-pts[0])*timebase-Fraction(i)/fps) for i,p in enumerate(pts))
 if error>timebase:raise ValueError('Variable native timing; explicitly exclude rather than retime')
 return {'frames':len(pts),'max_time_error_seconds':float(error),'time_base':str(timebase)}

def check_native_timing(path,fps):
 d=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=time_base:frame=best_effort_timestamp','-of','json',str(path)]))
 return check_timestamps([int(r['best_effort_timestamp']) for r in d['frames']],d['streams'][0]['time_base'],fps)

def decode(path,properties):
 p=properties;b=subprocess.check_output(['ffmpeg','-v','error','-threads','2','-i',str(path),'-vsync','0','-f','rawvideo','-pix_fmt','rgb24','-threads','2','pipe:1'])
 return np.frombuffer(b,np.uint8).reshape(-1,p['height'],p['width'],3)

def encode_target(frames,path,fps):
 n,h,w,_=frames.shape
 subprocess.run(['ffmpeg','-n','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',fps,'-i','pipe:0','-an','-c:v','libx264','-preset','medium','-crf','0','-pix_fmt','yuvj420p','-color_range','pc','-threads','2','-map_metadata','-1','-movflags','+faststart',str(path)],input=frames.tobytes(),check=True)

def fetch_source(row,cache):
 p=cache/(row['id']+'.mp4');proof=cache/(row['id']+'.identity.json');identity={'bucket':row['bucket'],'key':row['video_key'],'version_id':row['video_version_id'],'bytes':row['video_bytes']}
 if p.exists():
  if proof.exists():
   receipt=json.loads(proof.read_text());assert receipt['identity']==identity,'Raw version drift';expected=receipt['sha256']
  elif row.get('video_sha256'):expected=row['video_sha256']
  else:raise ValueError('Unverified existing Raw cache; use a new cache')
  if p.stat().st_size!=identity['bytes'] or sha(p)!=expected:raise ValueError('Raw cache hash drift')
  return p,expected
 part=p.with_suffix('.partial')
 if part.exists():raise ValueError('Incomplete download exists; preserve and use another cache')
 response=boto3.client('s3').get_object(Bucket=identity['bucket'],Key=identity['key'],VersionId=identity['version_id'])
 if response.get('VersionId')!=identity['version_id']:raise ValueError('S3 returned unexpected source version')
 with part.open('xb') as f:
  for block in iter(lambda:response['Body'].read(8*1024*1024),b''):f.write(block)
 response['Body'].close();digest=sha(part)
 if part.stat().st_size!=identity['bytes'] or (row.get('video_sha256') and row['video_sha256']!=digest):raise ValueError('Raw source integrity mismatch')
 part.rename(p);proof.write_text(json.dumps({'identity':identity,'sha256':digest},indent=2)+'\n');return p,digest

def inventory(path):return {p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(path.iterdir()) if p.is_file()}

def verify_sample(path,candidate,commit,config,expected=None):
 if {p.name for p in path.iterdir()}!={'input_video.mp4','target_video.mp4','prompt.txt','metadata.json'} or any(p.is_symlink() for p in path.iterdir()):raise ValueError('Four-file contract mismatch')
 m=json.loads((path/'metadata.json').read_text());validate_metadata(m,sample_id=path.name,expected_commit=commit,require_1_2=True)
 if m['optional']['candidate']!=candidate or (path/'prompt.txt').read_text()!=config['prompt']+'\n':raise ValueError('Candidate or prompt drift')
 for role in ['input','target']:
  observed,rate,_=inspect(path/f'{role}_video.mp4',True);timing=check_native_timing(path/f'{role}_video.mp4',rate)
  if timing['frames']!=observed['num_frames']:raise ValueError('Output timestamp count differs')
  if observed!={k:v for k,v in m['media'][role].items() if k!='file'}:raise ValueError('Media properties differ from metadata')
 a=decode(path/'input_video.mp4',m['media']['input']);b=decode(path/'target_video.mp4',m['media']['target'])
 if a.shape!=b.shape or not np.array_equal(gray(a),b):raise ValueError('Target is not the pixel-exact grayscale of Input')
 if np.ptp(a.astype(np.int16),axis=-1).mean()<5:raise ValueError('Input has insufficient color for this task')
 inv=inventory(path)
 if expected is not None and inv!=expected:raise ValueError('Existing output hash drift; no overwrite')
 return inv

def select_eligible(candidates,all_candidates,config,manifest,digest,selection):
 if manifest is not None:
  if not digest or sha(manifest)!=digest:raise ValueError('Qualified selection manifest digest mismatch')
  eligible=json.loads(manifest.read_text())
  if eligible['source_catalog_sha256']!=config['sources_manifest']['sha256'] or eligible['candidate_catalog_sha256']!=config['candidates_manifest']['sha256']:raise ValueError('Qualified selection binds another frozen source or candidate catalog')
  ordinals=eligible['eligible_ordinals']
  if len(ordinals)!=len(set(ordinals)) or any(not isinstance(i,int) for i in ordinals):raise ValueError('Invalid or duplicate qualified ordinals')
  known={c['ordinal'] for c in all_candidates}
  if not set(ordinals)<=known:raise ValueError('Qualified selection contains unknown candidate')
  allowed=set(ordinals)
  candidates=[c for c in candidates if c['ordinal'] in allowed]
 if selection=='all' and manifest is None:raise ValueError('Full selection requires a pinned qualified selection manifest')
 return candidates

def main():
 ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cache',type=Path,required=True);ap.add_argument('--selection',choices=['engineering','validation','all'],default='engineering');ap.add_argument('--num-samples',type=int);ap.add_argument('--eligible-manifest',type=Path);ap.add_argument('--eligible-sha256');args=ap.parse_args()
 if args.num_samples is not None and args.num_samples<1:ap.error('--num-samples must be positive')
 config=json.loads((ROOT/'config.json').read_text());repo=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','--show-toplevel'],text=True).strip()
 if subprocess.check_output(['git','-C',repo,'status','--porcelain','--untracked-files=all'],text=True).strip():raise ValueError('Generation requires clean committed source')
 commit=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip();cat=ROOT/config['sources_manifest']['path'];candidates_path=ROOT/config['candidates_manifest']['path']
 if sha(cat)!=config['sources_manifest']['sha256'] or sha(candidates_path)!=config['candidates_manifest']['sha256']:raise ValueError('Frozen catalog drift')
 sources={r['id']:r for r in json.loads(cat.read_text())};all_candidates=[json.loads(line) for line in gzip.open(candidates_path,'rt')]
 candidates=[r for r in all_candidates if args.selection=='all' or r['ordinal'] in config[args.selection+'_ordinals']]
 candidates=select_eligible(candidates,all_candidates,config,args.eligible_manifest,args.eligible_sha256,args.selection)
 if args.num_samples is not None:
  if args.num_samples>len(candidates):ap.error('Requested count exceeds declared candidates')
  candidates=candidates[:args.num_samples]
 if not candidates:raise ValueError('No candidates')
 args.output.mkdir(parents=True,exist_ok=True);args.cache.mkdir(parents=True,exist_ok=True);records=args.output/'.records';records.mkdir(exist_ok=True)
 lock=(records/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
 ident={'commit':commit,'config_sha256':sha(ROOT/'config.json'),'source_catalog_sha256':sha(cat),'candidate_catalog_sha256':sha(candidates_path),'selection':args.selection,'eligible_manifest_sha256':args.eligible_sha256,'ffmpeg':subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0],'numpy':np.__version__}
 ip=records/'run-identity.json'
 if ip.exists():
  if json.loads(ip.read_text())!=ident:raise ValueError('Existing output identity differs; use a fresh path')
 else:ip.write_text(json.dumps(ident,sort_keys=True,indent=2)+'\n')
 created=skipped=0;source_properties={}
 for c in candidates:
  sid=f"Task_548_{config['slug']}_{c['ordinal']:09d}";dest=args.output/sid;receipt=records/(sid+'.json')
  if dest.exists():
   if not receipt.exists():raise ValueError('Existing output has no receipt; preserve and inspect')
   verify_sample(dest,c,commit,config,json.loads(receipt.read_text()));skipped+=1;continue
  if receipt.exists():raise ValueError('Orphaned receipt')
  row=sources[c['source_id']]
  if c['split']!=split_for(row['id']):raise ValueError('Whole-source split drift')
  source,digest=fetch_source(row,args.cache)
  if row['id'] not in source_properties:
   props,fps,_=inspect(source,True);timing=check_native_timing(source,fps)
   if timing['frames']!=props['num_frames']:raise ValueError('Native frame count/timestamps disagree')
   source_properties[row['id']]=(props,fps)
  props,fps=source_properties[row['id']];start,n=frame_window(c['start_seconds'],config['clip_seconds'],fps)
  if not props['num_frames'] or start+n>props['num_frames']:raise ValueError('Candidate exceeds decoded source; record exclusion before freezing a formal catalog')
  tmp=Path(tempfile.mkdtemp(prefix='.'+sid+'-',dir=args.output));inp=tmp/'input_video.mp4';out=tmp/'target_video.mp4'
  # Accurate FFmpeg input seeking decodes the preceding keyframe and discards
  # earlier frames. A separate engineering audit compares against origin-frame trim.
  subprocess.run(['ffmpeg','-n','-v','error','-threads','2','-ss',f'{float(Fraction(start,1)/Fraction(fps)):.9f}','-i',str(source),'-frames:v',str(n),'-vsync','0','-an','-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-threads','2','-map_metadata','-1','-movflags','+faststart',str(inp)],check=True)
  iprops,ifps,_=inspect(inp,True);a=decode(inp,iprops)
  if len(a)!=n or ifps!=fps or (iprops['width'],iprops['height'])!=(props['width'],props['height']):raise ValueError('Source window properties differ')
  encode_target(gray(a),out,fps);oprops,ofps,_=inspect(out,True)
  if iprops!=oprops or fps!=ofps:raise ValueError('Input/Target timing differs')
  optional={'candidate':c,'source_version_id':row['video_version_id'],'source_sha256':digest,'source_metadata_version_id':row['metadata_version_id'],'source_metadata_sha256':row['metadata_sha256'],'source_title':row['title'],'source_creator':row['channel'],'source_url':'https://www.youtube.com/watch?v='+row['id'],'source_frame_start':start,'source_frame_count':n,'fps_rational':fps,'gray_rule':'floor((299R+587G+114B+500)/1000), replicated RGB','audio':'omitted in both videos'}
  m={'schema_version':'1.2','sample_id':sid,'task':{'id':'Task_548','name':config['slug'],'modality':'v2v'},'source':{'dataset':'FineVideo_subset_v1','split':c['split'],'sample_id':row['id'],'uri':'s3://'+row['bucket']+'/'+row['video_key']},'media':{'input':{'file':'input_video.mp4',**iprops},'target':{'file':'target_video.mp4',**oprops}},'pipeline':{'name':config['slug'],'version':'0.1.1','commit':commit},'optional':optional}
  m['identity']={'sample_fingerprint':compute_sample_fingerprint(m)};validate_metadata(m,sample_id=sid,expected_commit=commit,require_1_2=True);(tmp/'metadata.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');(tmp/'prompt.txt').write_text(config['prompt']+'\n')
  if dest.exists():raise ValueError('Concurrent output collision')
  tmp.rename(dest);inv=verify_sample(dest,c,commit,config)
  with receipt.open('x') as f:f.write(json.dumps(inv,sort_keys=True,indent=2)+'\n')
  created+=1;print(json.dumps({'sample_id':sid,'status':'PASS','frames':n,'fps':fps}),flush=True)
 print(json.dumps({'created':created,'skipped':skipped,'selected':len(candidates),'selection':args.selection,'commit':commit}),flush=True)
if __name__=='__main__':main()
