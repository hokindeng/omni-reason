import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,zipfile,pickle,io,concurrent.futures,hashlib
import numpy as np,cv2
import argparse,sys,shutil,hashlib
TASK_ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(TASK_ROOT))
from core.catalog import load_catalog
parser=argparse.ArgumentParser();parser.add_argument('--source-root',type=Path,required=True);parser.add_argument('--output-root',type=Path,required=True);args=parser.parse_args()
_,inventory,_,_=load_catalog(TASK_ROOT/'config');R=args.output_root;R.mkdir(parents=True,exist_ok=False)
for item in inventory['annotation_objects']:
 source=args.source_root/Path(item['key']).name
 if hashlib.sha256(source.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('annotation SHA256 mismatch')
 (R/source.name).symlink_to(source.resolve())
shutil.copyfile(TASK_ROOT/'config/census.json',R/'census.json')

O=R/'geometry-v1';O.mkdir(exist_ok=True);cv2.setNumThreads(1)
def safe(b):
 class U(pickle.Unpickler):
  def find_class(self,m,n):
   if(m,n)in{('numpy.core.multiarray','_reconstruct'),('numpy._core.multiarray','_reconstruct'),('numpy','ndarray'),('numpy','dtype'),('numpy.core.multiarray','scalar'),('numpy._core.multiarray','scalar'),('_codecs','encode')}:return super().find_class(m,n)
   raise ValueError((m,n))
 return U(io.BytesIO(b),encoding='latin1').load()
census=json.loads((R/'census.json').read_text());Z=zipfile.ZipFile(R/'keypoints2d.zip');members={Path(n).stem:n for n in Z.namelist()if n.endswith('.pkl')and '__MACOSX'not in n}
with zipfile.ZipFile(R/'cameras.zip')as z:
 mapping_name=next(n for n in z.namelist()if n.endswith('mapping.txt'));mapping=dict(l.split()for l in z.read(mapping_name).decode().splitlines()if len(l.split())==2);camsets={Path(n).stem:json.loads(z.read(n))for n in z.namelist()if n.endswith('.json')and '__MACOSX'not in n}
def solve(rec):
 seq=rec['sequence'];dest=O/(seq+'.json')
 if dest.exists():return json.loads(dest.read_text())
 if seq not in mapping:return {'sequence':seq,'error':'missing_camera_mapping','screen_pass':0}
 kp=safe(Z.read(members[seq]))['keypoints2d'];n=kp.shape[1];cams=sorted(camsets[mapping[seq]],key=lambda c:c['name']);joints=[11,12,15,16];Ps=[];norm=[]
 for v,c in enumerate(cams):
  Ps.append(np.c_[cv2.Rodrigues(np.array(c['rotation']))[0],np.array(c['translation'])]);norm.append(cv2.undistortPoints(kp[v][:,joints,:2].reshape(-1,1,2).astype(float),np.array(c['matrix']),np.array(c['distortions'])).reshape(n,4,2))
 Ps=np.array(Ps);norm=np.array(norm);conf=kp[:,:,joints,2];conf=np.where(np.isfinite(conf)&(conf>.5),conf,0);norm=np.nan_to_num(norm)
 A=np.stack([norm[...,0,None]*Ps[:,None,None,2,:]-Ps[:,None,None,0,:],norm[...,1,None]*Ps[:,None,None,2,:]-Ps[:,None,None,1,:]],axis=-2).transpose(1,2,0,3,4).reshape(n,4,18,4)
 weights=conf.transpose(1,2,0).copy()
 for iteration in range(5):
  weighted=A*np.repeat(np.sqrt(weights),2,axis=-1)[...,None];_,_,vh=np.linalg.svd(weighted,full_matrices=False);h=vh[:,:,-1];points=h[...,:3]/np.where(abs(h[...,3:])>1e-10,h[...,3:],np.nan)
  res=[]
  for v,c in enumerate(cams):
   projected=cv2.projectPoints(points.reshape(-1,3),np.array(c['rotation']),np.array(c['translation']),np.array(c['matrix']),np.array(c['distortions']))[0].reshape(n,4,2);res.append(np.linalg.norm(projected-kp[v][:,joints,:2],axis=-1))
  res=np.array(res).transpose(1,2,0);res=np.nan_to_num(res,nan=1e6,posinf=1e6);weights=conf.transpose(1,2,0)*np.minimum(1,6/np.maximum(res,1e-6))**2
 support=((res<12)&(conf.transpose(1,2,0)>.5)).sum(-1);valid=np.isfinite(points).all((1,2))&(support>=4).all(1)
 jumps=np.linalg.norm(np.diff(points[:,2:,:],axis=0),axis=-1).max(1);valid[1:]&=jumps<30
 units=[u for u in rec['units']if valid[u['start_annotation_frame']:u['start_annotation_frame']+121].all()]
 np.save(O/(seq+'-points.npy'),points);np.save(O/(seq+'-support.npy'),support)
 out={'sequence':seq,'candidate_count':rec['candidate_count'],'screen_pass':len(units),'units':units,'camera_setting':mapping[seq],'status':'geometry_screened_video_timing_pixel_QA_pending'};dest.write_text(json.dumps(out));return out
records=[r for r in census['records']if r['candidate_count']];summary={'task':'Task_589','phase':'geometry_running','sequences_total':len(records),'sequences_done':0,'screened':0,'screen_pass':0,'errors':[],'formal_qualified_count':None};(O/'summary.json').write_text(json.dumps(summary))
with concurrent.futures.ThreadPoolExecutor(max_workers=4)as ex:
 futures={ex.submit(solve,r):r['sequence']for r in records}
 for f in concurrent.futures.as_completed(futures):
  try:
   r=f.result()
   if r.get('error'):summary['errors'].append(r)
   summary['sequences_done']+=1;summary['screened']+=r.get('candidate_count',0);summary['screen_pass']+=r['screen_pass']
  except Exception as e:summary['errors'].append({'sequence':futures[f],'error':str(e)})
  (O/'summary.tmp').write_text(json.dumps(summary,indent=2));(O/'summary.tmp').replace(O/'summary.json')
summary['phase']='GEOMETRY_COMPLETE';(O/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))

assert not summary['errors']
for relative,expected in inventory['derived_artifacts'].items():
 if hashlib.sha256((R/relative).read_bytes()).hexdigest()!=expected:raise ValueError('geometry replay drift: '+relative)
(R/'reproduction.json').write_text(json.dumps({'status':'PASS','geometry_artifacts':len(inventory['derived_artifacts']),'annotation_objects':len(inventory['annotation_objects'])}))
