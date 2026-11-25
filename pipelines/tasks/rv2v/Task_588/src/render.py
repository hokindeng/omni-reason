"""Depth-tested propagation of a first-frame world-surface decal."""
import numpy as np
import cv2
NAME='reference_anchored_world_surface_decal_propagation'
PROMPT=('Keep the yellow arrow shown in the reference image attached to the same ground surface throughout the input video. '
        'Preserve its physical position, size and orientation while following the changing camera perspective. '
        'Hide portions occluded by foreground surfaces, and let the arrow leave the image when it moves out of view. '
        'Preserve the original scene, frame order and timing.')
Y,X=np.mgrid[:640,:640]
RAYS=np.stack([np.ones_like(X),(X-320)/320,(Y-320)/320],-1)
def clip_near(poly,near=.1):
 out=[]
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  ai,bi=a[0]>=near,b[0]>=near
  if ai:out.append(a)
  if ai!=bi:out.append(a+(b-a)*((near-a[0])/(b[0]-a[0])))
 return np.array(out,float).reshape(-1,3)
def render(rgb,depth,translation,rotation,polygon):
 rgb=np.asarray(rgb);depth=np.asarray(depth);t=np.asarray(translation,float);rot=np.asarray(rotation,float);poly=np.asarray(polygon,float)
 if rgb.shape!=(640,640,3) or depth.shape!=(640,640):raise ValueError('bad source dimensions')
 if t.shape!=(3,)or rot.shape!=(3,3)or poly.ndim!=2 or poly.shape[1]!=3 or len(poly)<3:raise ValueError('bad geometry shape')
 if not np.isfinite(t).all()or not np.isfinite(rot).all()or not np.isfinite(poly).all()or np.ptp(poly[:,2])>1e-7:raise ValueError('bad fixed horizontal plane')
 cam=clip_near((poly-t)@rot);mask=np.zeros((640,640),np.uint8)
 if len(cam)>=3:
  q=np.stack([320+320*cam[:,1]/cam[:,0],320+320*cam[:,2]/cam[:,0]],1)
  cv2.fillPoly(mask,[np.rint(q).astype(np.int32)],1)
 dirs=RAYS@rot.T;dist=np.divide(poly[0,2]-t[2],dirs[...,2],out=np.full((640,640),np.nan),where=abs(dirs[...,2])>1e-8)
 visible=(mask>0)&np.isfinite(depth)&(dist>0)&(abs(depth-dist)<np.maximum(.08,.018*dist))
 target=rgb.copy();target[visible]=(.2*rgb[visible]+.8*np.array([30,220,255])).astype(np.uint8)
 return target,visible
