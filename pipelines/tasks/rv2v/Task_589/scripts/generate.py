#!/usr/bin/env python3
"""Build source-bound engineering samples; Stage publication is separate."""
from pathlib import Path
import argparse,sys,os,json,hashlib,subprocess,tempfile,shutil,fcntl
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,cv2,boto3
from core.base import compute_sample_fingerprint,validate_sample_directory
from src.render import NAME,PROMPT,screen_positions,frame
from core.catalog import load_catalog,selected_rows

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def command(args,**kw):return subprocess.check_output(args,stderr=subprocess.PIPE,**kw)
def clean_commit():
 h=command(['git','-C',str(ROOT),'rev-parse','HEAD']).decode().strip()
 if command(['git','-C',str(ROOT),'status','--porcelain']).strip():raise ValueError('producing checkout must be clean')
 return h

def encode(frames,path,fps):
 if path.exists():raise FileExistsError(path)
 p=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','bgr24','-s','512x512','-r',fps,'-i','pipe:0','-an','-c:v','libx264','-threads','1','-preset','fast','-crf','17','-pix_fmt','yuv420p','-enc_time_base',str(1/Fraction(fps)),'-video_track_timescale',str(Fraction(fps).numerator),'-movflags','+faststart',str(path)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
 try:
  for im in frames:p.stdin.write(im.tobytes())
  p.stdin.close();err=p.stderr.read();status=p.wait()
  if status:raise RuntimeError('target encoding failed')
 finally:
  if p.poll() is None:p.kill();p.wait()

def media(path):
 s=json.loads(command(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(path)]))['streams'][0]
 command(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(path),'-map','0:v:0','-an','-threads','1','-f','null','-'])
 if int(s['nb_read_frames'])!=120:raise ValueError('wrong frame count')
 return {'file':path.name,'width':s['width'],'height':s['height'],'fps':float(Fraction(s['avg_frame_rate'])),'num_frames':120}

def build(rec,u,ordinal,source,out,cache,commit,inventory):
 s3=boto3.client('s3',region_name='us-east-2');local=cache/(hashlib.sha256((rec['key']+'@'+rec['version_id']).encode()).hexdigest()[:20]+'.mp4');receipt=local.with_suffix('.json')
 if not local.exists():
  s3.download_file('__OMNI_TV2V_BUCKET__',rec['key'],str(local),ExtraArgs={'VersionId':rec['version_id']})
  receipt.write_text(json.dumps({'key':rec['key'],'version_id':rec['version_id'],'sha256':sha(local)}))
 binding=json.loads(receipt.read_text())
 if binding['key']!=rec['key']or binding['version_id']!=rec['version_id']or binding['sha256']!=sha(local):raise ValueError('cached source identity drift')
 if local.stat().st_size!=rec['bytes']:raise ValueError('source byte count mismatch')
 fps=Fraction(rec['video']['avg_frame_rate']);start=u['video_start_frame'];idx=np.rint((start+np.arange(120))/float(fps)*60).astype(int)
 pp=source/'geometry-v1'/(rec['sequence']+'-points.npy');sp=source/'geometry-v1'/(rec['sequence']+'-support.npy')
 for path in [pp,sp]:
  if sha(path)!=inventory['derived_artifacts'][str(path.relative_to(source))]:raise ValueError('reproduced geometry identity drift')
 points=np.load(pp)[idx];support=np.load(sp)[idx]
 if np.min(support)<4:raise ValueError('insufficient geometry support')
 pos=screen_positions(points)
 if np.any(pos[...,0]<36)or np.any(pos[...,0]>476)or np.any(pos[...,1]<103)or np.any(pos[...,1]>477):raise ValueError('fixed_view_out_of_bounds')
 sid=f'Task_589_{NAME}_{ordinal:09d}';dest=out/sid
 with tempfile.TemporaryDirectory(dir=out,prefix='.build-')as temp:
  d=Path(temp);(d/'reference').mkdir();cv2.imwrite(str(d/'reference/initial.png'),frame(pos,0,float(fps)))
  command(['ffmpeg','-v','error','-nostdin','-n','-threads','1','-i',str(local),'-vf',f'trim=start_frame={start}:end_frame={start+120},setpts=PTS-STARTPTS,scale=640:360:flags=lanczos','-an','-c:v','libx264','-threads','1','-crf','17','-pix_fmt','yuv420p','-fps_mode','cfr','-r',str(fps),'-enc_time_base',str(1/fps),'-video_track_timescale',str(fps.numerator),'-movflags','+faststart',str(d/'input_video.mp4')])
  encode((frame(pos,i,float(fps))for i in range(120)),d/'target_video.mp4',str(fps))
  (d/'prompt.txt').write_text(PROMPT+'\n');ref=d/'reference/initial.png'
  group=rec['sequence'];split='test'if int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%10==0 else 'train'
  m={'schema_version':'1.0','sample_id':sid,'task':{'id':'Task_589','name':NAME,'modality':'rv2v'},'source':{'dataset':'AIST++ multi-view annotations and AIST Dance DB RGB','split':split,'sample_id':f'{rec["name"]}:{start}:120','uri':'s3://__OMNI_TV2V_BUCKET__/'+rec['key']},'media':{'input':media(d/'input_video.mp4'),'target':media(d/'target_video.mp4')},'reference':{'directory':'reference','assets':[{'path':'reference/initial.png','mime_type':'image/png','bytes':ref.stat().st_size,'sha256':sha(ref),'properties':{'width':512,'height':512}}]},'pipeline':{'name':NAME,'version':'0.2.0-frozen-catalog','commit':commit},'optional':{'source_version_id':rec['version_id'],'source_sha256':sha(local),'annotation_points_sha256':sha(pp),'video_start_frame':start,'annotation_indices':idx.tolist(),'source_sequence_group':group,'coordinates':'world XZ in source calibration units; initial ankle midpoint origin; 0.8 pixels/source unit','ground_truth':'robust triangulation from official calibrated multiview 2D joints; not motion-model inference','source_freeze_sha256':sha(ROOT/'config/freeze.json')},'identity':{}}
  if abs(m['media']['input']['fps']-m['media']['target']['fps'])>1e-8:raise ValueError('Input/Target timebase mismatch')
  timelines=[]
  for video in ['input_video.mp4','target_video.mp4']:
   frames=json.loads(command(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(d/video)]))['frames']
   timelines.append([f['best_effort_timestamp_time'] for f in frames])
  if timelines[0]!=timelines[1]or len(timelines[0])!=120:raise ValueError('Input/Target frame timestamp mismatch')
  m['identity']['sample_fingerprint']=compute_sample_fingerprint(m);(d/'metadata.json').write_text(json.dumps(m,indent=2)+'\n')
  if dest.exists():
   old={str(p.relative_to(dest)):sha(p)for p in dest.rglob('*')if p.is_file()};new={str(p.relative_to(d)):sha(p)for p in d.rglob('*')if p.is_file()}
   if old!=new:raise ValueError('resume conflict: retained original')
  else:
   # A unique output root / single invocation owns this engineering batch.
   d.rename(dest)
  validate_sample_directory(dest,expected_commit=commit)
 return {'sample_id':sid,'source_sequence':group,'genre':group.split('_')[0],'split':split,'source':rec['name'],'start':start,'files':{str(p.relative_to(dest)):sha(p)for p in dest.rglob('*')if p.is_file()}}

def main():
 a=argparse.ArgumentParser();a.add_argument('--source-root',type=Path,required=True);a.add_argument('--output-root',type=Path,required=True);a.add_argument('--num-samples',type=int);a.add_argument('--full',action='store_true');args=a.parse_args()
 commit=clean_commit();freeze,inventory,rows,selection=load_catalog(ROOT/'config');chosen=selected_rows(rows,selection,args.full,args.num_samples)
 # Annotation identity and the independently reproduced geometry are both bound.
 for r in inventory['annotation_objects']:
  path=args.source_root/Path(r['key']).name
  if path.stat().st_size!=r['bytes']or sha(path)!=r['sha256']:raise ValueError('annotation source identity drift')
 args.output_root.mkdir(parents=True,exist_ok=True);cache=args.output_root.parent/'rgb-cache';cache.mkdir(exist_ok=True)
 with (args.output_root.parent/'generation.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  results=[]
  for row in chosen:
   rec=inventory['videos'][row['source_name']]
   results.append(build(rec,row,row['ordinal'],args.source_root,args.output_root,cache,commit,inventory))
   report={'status':'RUNNING','commit':commit,'samples':results,'expected_full_count':len(rows),'full':args.full,'source_freeze_sha256':sha(ROOT/'config/freeze.json')}
   (args.output_root.parent/'progress.json').write_text(json.dumps(report,indent=2))
  report['status']='SAMPLES_COMPLETE';(args.output_root.parent/'progress.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({'status':report['status'],'sample_count':len(results),'commit':commit}))
if __name__=='__main__':main()
