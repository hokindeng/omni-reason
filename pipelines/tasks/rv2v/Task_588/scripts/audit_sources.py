#!/usr/bin/env python3
"""Re-read exact Raw members; independently reconstruct first-frame anchor and ray-test every frame."""
from pathlib import Path
import sys,json,hashlib,io,zipfile,argparse,concurrent.futures,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,cv2,boto3
from scipy.spatial.transform import Rotation
from core.catalog import load_catalog
from src.source import VersionedObject
from src.render import render
cv2.setNumThreads(1)
shape=np.array([[-.18,-.5],[.18,-.5],[.18,.1],[.43,.1],[0,.7],[-.43,.1],[-.18,.1]])
def sha(b):return hashlib.sha256(b).hexdigest()
def anchor(depth,pose,rotation):
 candidates=[];gy,gx=np.mgrid[0:640:4,0:640:4];rays=np.stack([np.ones_like(gx),(gx-320)/320,(gy-320)/320],-1)@rotation.T
 for cy in (340,355,370,390,420,460):
  for cx in (200,260,320,380,440):
   yy,xx=np.meshgrid(np.arange(cy-16,cy+17,2),np.arange(cx-20,cx+21,2),indexing='ij');d=depth[yy,xx]
   points=(np.stack([np.ones_like(xx),(xx-320)/320,(yy-320)/320],-1)*d[...,None])@rotation.T+pose[:3]
   good=np.isfinite(points).all(-1)&(d>.5)&(d<18)
   if good.mean()<.95:continue
   z=np.median(points[good,2]);error=np.quantile(abs(points[good,2]-z),.9);center_depth=float(depth[cy,cx])
   if error>.06 or not .2<z-pose[2]<5:continue
   center=np.array([1.,(cx-320)/320,(cy-320)/320])*center_depth@rotation.T+pose[:3];center[2]=z
   forward=rotation[:,0].copy();forward[2]=0
   if np.linalg.norm(forward)<.1:continue
   forward/=np.linalg.norm(forward);side=np.array([-forward[1],forward[0],0]);extent=np.clip(center_depth*.25,.4,2.5)
   polygon=center+extent*(shape[:,0,None]*side+shape[:,1,None]*forward)
   pc=(polygon-pose[:3])@rotation
   if (pc[:,0]<.1).any():continue
   uv=np.column_stack((320+320*pc[:,1]/pc[:,0],320+320*pc[:,2]/pc[:,0]))/4
   mask=np.zeros((160,160),np.uint8);cv2.fillPoly(mask,[np.rint(uv).astype(np.int32)],1)
   distance=np.divide(z-pose[2],rays[...,2],out=np.full((160,160),np.nan),where=abs(rays[...,2])>1e-8)
   good=(mask>0)&np.isfinite(depth[::4,::4])&(distance>0)&(abs(depth[::4,::4]-distance)<np.maximum(.08,.018*distance))
   if good.sum()<40 or good.sum()/max(int(mask.sum()),1)<.9:continue
   candidates.append((min(center_depth,10)*100-error*500,polygon))
 if not candidates:raise ValueError('No independently supported first-frame anchor')
 return max(candidates,key=lambda x:x[0])[1]
def member_map(z):
 n=[n for n in z.namelist() if n.endswith('.png') and '__MACOSX'not in n];m={int(Path(n).name.split('_')[0]):n for n in n};assert len(n)==len(m);return m

def audit(row,rec,cases):
 sid=f"Task_588_reference_anchored_world_surface_decal_propagation_{row['ordinal']:09d}";folder=cases/sid;m=json.loads((folder/'metadata.json').read_text());s=boto3.client('s3',region_name='us-east-2');raw=rec['source_objects']
 with zipfile.ZipFile(VersionedObject(s,'__OMNI_TV2V_BUCKET__',raw['metadata']))as z:
  names=[n for n in z.namelist()if n.endswith('pose_lcam_front.txt')and '__MACOSX'not in n];assert len(names)==1;pb=z.read(names[0])
 assert sha(pb)==rec['pose_sha256']==m['optional']['pose_sha256']
 start=row['start_frame'];poses=np.loadtxt(io.BytesIO(pb))[start:start+30];rots=Rotation.from_quat(poses[:,3:]).as_matrix();poly=np.array(row['polygon_world']);assert np.array_equal(poly,m['optional']['polygon_world'])
 yy,xx=np.mgrid[:640,:640];rays=np.stack([np.ones_like(xx),(xx-320)/320,(yy-320)/320],-1);checks=[]
 with zipfile.ZipFile(VersionedObject(s,'__OMNI_TV2V_BUCKET__',raw['rgb']))as rz,zipfile.ZipFile(VersionedObject(s,'__OMNI_TV2V_BUCKET__',raw['depth']))as dz:
  rm,dm=member_map(rz),member_map(dz)
  for k in range(30):
   i=start+k;rb,db=rz.read(rm[i]),dz.read(dm[i]);observed=m['optional']['member_hashes'][k];assert observed=={'frame':i,'rgb_sha256':sha(rb),'depth_sha256':sha(db)}
   rgb=cv2.imdecode(np.frombuffer(rb,np.uint8),1);depth=cv2.imdecode(np.frombuffer(db,np.uint8),-1).view('<f4').squeeze();pose=poses[k];rot=rots[k]
   if k==0:assert np.allclose(anchor(depth,pose,rot),poly,rtol=0,atol=1e-10),'first-frame anchor drift'
   target,painted=render(rgb,depth,pose[:3],rot,poly)
   if k==0:assert np.array_equal(cv2.imread(str(folder/'reference/initial.png')),target),'reference not first frame'
   directions=rays@rot.T;t=np.divide(poly[0,2]-pose[2],directions[...,2],out=np.full((640,640),np.nan),where=abs(directions[...,2])>1e-8)
   points=pose[:3]+t[...,None]*directions;px,py=points[...,0],points[...,1];inside=np.zeros((640,640),bool)
   for a,b in zip(poly,np.roll(poly,-1,axis=0)):
    if b[1]!=a[1]:inside^=((a[1]>py)!=(b[1]>py))&(px<(b[0]-a[0])*(py-a[1])/(b[1]-a[1])+a[0])
   oracle=inside&(t>=.1)&np.isfinite(depth)&(abs(depth-t)<np.maximum(.08,.018*t))
   # Check actual projected edge distance, including thin subpixel arrow tips.
   # A dilated sampled interior misses an edge when no pixel center lies inside that tip.
   mismatch=oracle!=painted;interior_errors=0;cam=(poly-pose[:3])@rot;clipped=[]
   for va,vb in zip(cam,np.roll(cam,-1,axis=0)):
    if va[0]>=.1:clipped.append(va)
    if (va[0]>=.1)!=(vb[0]>=.1):clipped.append(va+(vb-va)*((.1-va[0])/(vb[0]-va[0])))
   if mismatch.any():
    if len(clipped)<3:raise AssertionError('paint outside clipped polygon')
    cp=np.array(clipped);uv=np.column_stack((320+320*cp[:,1]/cp[:,0],320+320*cp[:,2]/cp[:,0])).astype('float32')
    for y,x in np.argwhere(mismatch):
     if abs(cv2.pointPolygonTest(uv,(int(x),int(y)),True))>2:interior_errors+=1
   assert interior_errors==0,f'world-space ray oracle mismatch frame {i}: {interior_errors}'
   assert np.array_equal(target[~painted],rgb[~painted]);assert painted.sum()==m['optional']['visible_pixels'][k]
   checks.append({'frame':i,'visible_pixels':int(painted.sum()),'interior_oracle_mismatches':interior_errors,'raster_boundary_disagreements':int((oracle!=painted).sum())})
 return {'sample_id':sid,'status':'PASS','anchor_rebuilt_from_first_raw_depth_only':True,'frames':checks,'source_sha256':sha(json.dumps(raw,sort_keys=True).encode())}
def main():
 p=argparse.ArgumentParser();p.add_argument('--cases',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();_,inventory,rows,selection=load_catalog(ROOT/'config')
 with concurrent.futures.ThreadPoolExecutor(max_workers=4)as pool:results=list(pool.map(lambda i:audit(rows[i],inventory['records'][rows[i]['trajectory']],a.cases),selection))
 d={'status':'PASS','source':'exact-version RGB/depth/pose ZIP members','sample_count':len(results),'frames_checked':30*len(results),'scope':'Formal Validation source replay; independent first-frame anchor and world-space ray-casting interior oracle; 2px raster edge tolerance; no claim of full archive rehash or future visibility','samples':results,'script_sha256':sha(Path(__file__).read_bytes())}
 a.output.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps({k:v for k,v in d.items()if k!='samples'}))
if __name__=='__main__':main()
