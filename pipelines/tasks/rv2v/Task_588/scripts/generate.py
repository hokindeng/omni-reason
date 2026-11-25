#!/usr/bin/env python3
"""Create bounded, source-bound RV2V engineering samples without Raw copies."""
from pathlib import Path
import sys,os,json,argparse,hashlib,subprocess,zipfile,io,tempfile,fcntl,concurrent.futures
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,cv2,boto3
from scipy.spatial.transform import Rotation
from core.base import compute_sample_fingerprint,validate_sample_directory
from src.render import NAME,PROMPT,render
from src.source import VersionedObject
from core.catalog import load_catalog, selected_rows
cv2.setNumThreads(1)
def sha(b):return hashlib.sha256(b).hexdigest()
def cmd(a,**kw):return subprocess.check_output(a,stderr=subprocess.PIPE,**kw)
def encode(frames,p):
 proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','bgr24','-s','640x640','-r','10','-i','pipe:0','-an','-c:v','libx264','-threads','1','-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(p)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
 try:
  for x in frames:proc.stdin.write(x.tobytes())
  proc.stdin.close();proc.stderr.read()
  if proc.wait():raise RuntimeError('encoding failed')
 finally:
  if proc.poll()is None:proc.kill();proc.wait()
 s=json.loads(cmd(['ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(p)]))['streams'][0]
 if s['nb_read_frames']!='30'or s['avg_frame_rate']!='10/1':raise ValueError('frame/timing drift')
 cmd(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(p),'-an','-threads','1','-f','null','-'])
 return {'file':p.name,'width':640,'height':640,'fps':10,'num_frames':30}
def members(z):
 rows=[n for n in z.namelist()if n.endswith('.png')and '__MACOSX'not in n];m={int(Path(n).name.split('_')[0]):n for n in rows}
 if len(m)!=len(rows):raise ValueError('duplicate frame ids')
 return m

def build(item,records,polygons,out,commit):
 ordinal,u=item;rec=records[u['trajectory']];start=u['start_frame'];poly=np.array(polygons[u['trajectory'],start]);client=boto3.client('s3',region_name='us-east-2');raw=rec['source_objects']
 with zipfile.ZipFile(VersionedObject(client,'__OMNI_TV2V_BUCKET__',raw['metadata']))as z:
  names=[n for n in z.namelist()if n.endswith('pose_lcam_front.txt')and '__MACOSX'not in n]
  if len(names)!=1:raise ValueError('ambiguous poses')
  pb=z.read(names[0])
 if sha(pb)!=rec['pose_sha256']:raise ValueError('pose byte identity drift')
 poses=np.loadtxt(io.BytesIO(pb))[start:start+30];rots=Rotation.from_quat(poses[:,3:]).as_matrix();inputs=[];targets=[];visible=[];member_hashes=[]
 with zipfile.ZipFile(VersionedObject(client,'__OMNI_TV2V_BUCKET__',raw['rgb']))as rz,zipfile.ZipFile(VersionedObject(client,'__OMNI_TV2V_BUCKET__',raw['depth']))as dz:
  rm,dm=members(rz),members(dz)
  for k,i in enumerate(range(start,start+30)):
   rb,db=rz.read(rm[i]),dz.read(dm[i]);rgb=cv2.imdecode(np.frombuffer(rb,np.uint8),1);packed=cv2.imdecode(np.frombuffer(db,np.uint8),-1)
   if packed is None or packed.shape!=(640,640,4):raise ValueError('bad packed depth')
   depth=packed.view('<f4').squeeze();target,mask=render(rgb,depth,poses[k,:3],rots[k],poly)
   if not np.array_equal(target[~mask],rgb[~mask]):raise ValueError('renderer modified non-decal pixels')
   inputs.append(rgb);targets.append(target);visible.append(int(mask.sum()));member_hashes.append({'frame':i,'rgb_sha256':sha(rb),'depth_sha256':sha(db)})
 if visible[0]<640:raise ValueError('first-frame visibility drift')
 sid=f'Task_588_{NAME}_{ordinal:09d}';dest=out/sid
 with tempfile.TemporaryDirectory(prefix='.build-',dir=out)as tmp:
  d=Path(tmp);(d/'reference').mkdir();cv2.imwrite(str(d/'reference/initial.png'),targets[0]);ref=d/'reference/initial.png'
  media={'input':encode(inputs,d/'input_video.mp4'),'target':encode(targets,d/'target_video.mp4')};(d/'prompt.txt').write_text(PROMPT+'\n')
  environment=u['trajectory'].split('/')[0];split='test'if int(hashlib.sha256(environment.encode()).hexdigest()[:8],16)%5==0 else'train'
  m={'schema_version':'1.0','sample_id':sid,'task':{'id':'Task_588','name':NAME,'modality':'rv2v'},'source':{'dataset':'TartanGround','split':split,'sample_id':f'{u["trajectory"]}:{start}:30','uri':'s3://__OMNI_TV2V_BUCKET__/'+raw['rgb']['key']},'media':media,'reference':{'directory':'reference','assets':[{'path':'reference/initial.png','mime_type':'image/png','bytes':ref.stat().st_size,'sha256':sha(ref.read_bytes()),'properties':{'width':640,'height':640}}]},'pipeline':{'name':NAME,'version':'0.2.0','commit':commit},'optional':{'source_objects':raw,'pose_sha256':sha(pb),'member_hashes':member_hashes,'polygon_world':poly.tolist(),'visible_pixels':visible,'start_frame':start,'split_group':environment,'later_visibility_requirement':False,'scope':'frozen validation or full selection; generation does not assert human acceptance','read_scope':'exact-version ZIP members with CRC and retained SHA256; archive SHA256 retained from existing Raw manifest, not claimed re-read here'},'identity':{}}
  m['identity']['sample_fingerprint']=compute_sample_fingerprint(m);(d/'metadata.json').write_text(json.dumps(m,indent=2)+'\n')
  if dest.exists():
   old={str(p.relative_to(dest)):sha(p.read_bytes())for p in dest.rglob('*')if p.is_file()};new={str(p.relative_to(d)):sha(p.read_bytes())for p in d.rglob('*')if p.is_file()}
   if old!=new:raise ValueError('existing sample differs; retained without overwrite')
  else:d.rename(dest)
  validate_sample_directory(dest,expected_commit=commit)
 return {'sample_id':sid,'trajectory':u['trajectory'],'start':start,'split':split,'visible_pixels':visible,'scope':'frozen-catalog','files':{str(p.relative_to(dest)):sha(p.read_bytes())for p in dest.rglob('*')if p.is_file()}}

def main():
 p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--full',action='store_true');p.add_argument('--num-samples',type=int);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 if (a.num_samples is not None and a.num_samples<1) or not 1<=a.workers<=8:raise ValueError('invalid sample/worker count')
 if cmd(['git','-C',str(ROOT),'status','--porcelain']).strip():raise ValueError('dirty producing checkout')
 commit=cmd(['git','-C',str(ROOT),'rev-parse','HEAD']).decode().strip();a.output_root.mkdir(parents=True,exist_ok=True)
 with (a.output_root.parent/'generation.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  freeze,inventory,rows,selection=load_catalog(ROOT/'config')
  records=inventory['records'];polygons={(r['trajectory'],r['start_frame']):r['polygon_world'] for r in rows}
  chosen=[(r['ordinal'],r) for r in selected_rows(rows,selection,a.full,a.num_samples)]
  (a.output_root.parent/'selection.json').write_text(json.dumps({'commit':commit,'freeze_sha256':sha((ROOT/'config/freeze.json').read_bytes()),'selected':chosen},indent=2))
  results=[]
  with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers)as pool:
   fs=[pool.submit(build,r,records,polygons,a.output_root,commit)for r in chosen]
   for f in fs:
    results.append(f.result());(a.output_root.parent/'progress.json').write_text(json.dumps({'phase':'RUNNING','samples':results,'commit':commit},indent=2))
  (a.output_root.parent/'progress.json').write_text(json.dumps({'phase':'SAMPLES_COMPLETE','samples':results,'commit':commit,'formal_gate':False},indent=2));print(json.dumps({'phase':'SAMPLES_COMPLETE','samples':len(results),'commit':commit}))
if __name__=='__main__':main()
