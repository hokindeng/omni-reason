#!/usr/bin/env python3
import cv2,json,hashlib,subprocess,sys
from pathlib import Path
import numpy as np
B=Path("/data/task261");ITEM=sys.argv[1];S=Path(sys.argv[2]);G=Path(sys.argv[3]);R=Path(sys.argv[4])
VISUAL_ROOTS=[B/"confidence-fusion-v1/results",B/"confidence-fusion-extension-v1/results",B/"human-feedback-repair-v1-r2/results",B/"human-feedback-repair-v1/results"]
DEV=set()
def read(p,gray=False):
 c=cv2.VideoCapture(str(p))
 if not c.isOpened():raise RuntimeError("open "+str(p))
 a=[];fps=c.get(cv2.CAP_PROP_FPS) or 15
 while 1:
  ok,x=c.read()
  if not ok:break
  a.append(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) if gray else x)
 c.release();return a,fps
def small_dil(m,r):
 if not m.any():return np.zeros_like(m)
 k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1));return cv2.dilate(m.astype(np.uint8),k)>0
def near(m,r):
 if not m.any():return np.zeros_like(m)
 return cv2.distanceTransform((~m).astype(np.uint8),cv2.DIST_L2,3)<=r
def ero(m,r):
 if not m.any():return np.zeros_like(m)
 k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1));return cv2.erode(m.astype(np.uint8),k)>0
def warp(m,dx,dy):
 return cv2.warpAffine(m.astype(np.uint8),np.float32([[1,0,dx],[0,1,dy]]),(m.shape[1],m.shape[0]),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
def dice(a,b):
 z=a.sum()+b.sum();return float(2*(a&b).sum()/z) if z else 1.
def episode_shift(panda,visual,arm,robot):
 ids=np.linspace(0,len(panda)-1,min(36,len(panda))).round().astype(int)
 ps=[];ts=[]
 for i in ids:
  p=cv2.resize(panda[i].astype(np.uint8),(panda[i].shape[1]//4,panda[i].shape[0]//4),interpolation=cv2.INTER_NEAREST)>0
  t=cv2.resize((visual[i]|arm[i]|robot[i]).astype(np.uint8),(p.shape[1],p.shape[0]),interpolation=cv2.INTER_NEAREST)>0
  t=t&small_dil(p,20);ps.append(p);ts.append(t)
 def score(dx,dy):
  vals=[]
  for p,t in zip(ps,ts):
   q=warp(p,dx,dy);inter=float((q&t).sum());pa=max(1.,float(q.sum()));ta=max(1.,float(t.sum()))
   precision=inter/pa;dc=2*inter/(pa+ta);vals.append(.65*precision+.35*dc)
  vals=np.sort(vals);return float(vals[len(vals)//2:].mean())
 cand=[]
 for dx in range(-6,7):
  for dy in range(-6,7):cand.append((score(dx,dy),dx,dy))
 cand.sort(reverse=True);best,dx,dy=cand[0];zero=score(0,0)
 if best<zero+.012:best,dx,dy=zero,0,0
 return (dx*4,dy*4),best,zero,best-zero
def appearance_model(frames,masks,fallback):
 z=[];step=max(1,len(frames)//36)
 for i in range(0,len(frames),step):
  lab=cv2.cvtColor(frames[i],cv2.COLOR_BGR2LAB);m=masks[i]
  if m.sum()<120:m=fallback[i]
  q=lab[m]
  if len(q):z.append(q[::max(1,len(q)//1200)])
 if not z:return np.array([[128,128,128]],np.float32),38.
 x=np.concatenate(z).astype(np.float32)
 if len(x)>30000:x=x[::max(1,len(x)//30000)]
 k=min(6,max(1,len(x)//150));cv2.setRNGSeed(261);_,_,c=cv2.kmeans(x,k,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.5),3,cv2.KMEANS_PP_CENTERS)
 d=np.full(len(x),np.inf,np.float32)
 for cc in c:d=np.minimum(d,np.sqrt(np.sum((x-cc)**2,axis=1)))
 threshold=float(np.clip(np.percentile(d,95)+7,28,52));return c,threshold
def appearance(f,c,t):
 lab=cv2.cvtColor(f,cv2.COLOR_BGR2LAB).astype(np.float32);d=np.full(lab.shape[:2],np.inf,np.float32)
 for x in c:d=np.minimum(d,np.sum((lab-x)**2,axis=2))
 return d<=t*t
def clean_visual(visual,model,semantic):
 out=[]
 for i,v in enumerate(visual):
  temporal=np.zeros_like(v)
  if i>0:temporal|=near(visual[i-1],12)
  if i+1<len(visual):temporal|=near(visual[i+1],12)
  n,labels=cv2.connectedComponents(v.astype(np.uint8))
  keep=np.zeros_like(v)
  model70=near(model[i],70);model125=near(model[i],125);sem10=small_dil(semantic[i],10)
  for k in range(1,n):
   c=labels==k;area=int(c.sum())
   if area<35:continue
   if (c&model70).any() or (c&sem10).any() or (((c&temporal).sum()/area)>.58 and (c&model125).any()):keep|=c
  out.append(keep)
 return out
def tint(f,m):
 x=f.copy();s=m>0;g=np.zeros_like(f);g[:,:,1]=255;x[s]=(.45*x[s]+.55*g[s]).astype(np.uint8);q,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(x,q,-1,(0,255,0),2,cv2.LINE_AA);return x
def enc(p,w,h,fps):
 return subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s:v",f"{w}x{h}","-r",f"{fps:.8f}","-i","-","-an","-c:v","libx264","-preset","medium","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(p)],stdin=subprocess.PIPE)
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for x in iter(lambda:f.read(1048576),b""):h.update(x)
 return h.hexdigest()
items=[ITEM]
for item in items:
 out=R/"results"/item
 if out.exists():raise RuntimeError("exists "+str(out))
 out.mkdir(parents=True)
 source=None
 for root in VISUAL_ROOTS:
  p=root/item/"binary-mask.mp4"
  if p.exists():source=p;break
 if source is None:source=S/item/"final/binary-mask.mp4"
 frames,fps=read(S/item/"final/original-video.mp4");vr,vfps=read(source,1);par,gfps=read(G/item/"genesis-panda-mask.mp4",1);grr,_=read(G/item/"genesis-gripper-mask.mp4",1)
 ar,_=read(S/item/"robotseg/arm/binary-mask.mp4",1);gir,_=read(S/item/"robotseg/gripper/binary-mask.mp4",1);rr,_=read(S/item/"robotseg/robot/binary-mask.mp4",1)
 lens={len(frames),len(vr),len(par),len(grr),len(ar),len(gir),len(rr)}
 if len(lens)!=1:raise RuntimeError(item+" lengths "+str(lens))
 if abs(fps-vfps)>.05 or abs(fps-gfps)>.05:raise RuntimeError(item+" fps")
 visual=[x>=128 for x in vr];panda=[x>=128 for x in par];grip=[x>=128 for x in grr];arm=[x>=128 for x in ar];gsem=[x>=128 for x in gir];robot=[x>=128 for x in rr];semantic=[a|g|r for a,g,r in zip(arm,gsem,robot)]
 shift,align,zero,improvement=episode_shift(panda,visual,arm,robot);ap=[warp(x,*shift) for x in panda];ag=[warp(x,*shift) for x in grip];model=[p|g for p,g in zip(ap,ag)]
 vclean=clean_visual(visual,model,semantic)
 atrust=[v&p for v,p in zip(vclean,ap)];gtrust=[v&g for v,g in zip(vclean,ag)];ac,ath=appearance_model(frames,atrust,vclean);gc,gth=appearance_model(frames,gtrust,atrust)
 padd=[];gadd=[]
 for f,v,p,g,a,gs,r in zip(frames,vclean,ap,ag,arm,gsem,robot):
  aa=appearance(f,ac,ath);ga=appearance(f,gc,gth)
  pa=p&(aa|small_dil(a|r,10)|small_dil(v,12))
  gg=g&(ga|small_dil(gs,18)|near(v,28))
  if align>=.52:gg|=ero(g,2)
  padd.append(pa&~v);gadd.append(gg&~v)
 def temporal_gate(seq,radius):
  q=[]
  for i,m in enumerate(seq):
   support=np.zeros_like(m)
   if i>0:support|=near(seq[i-1],radius)
   if i+1<len(seq):support|=near(seq[i+1],radius)
   q.append(m&support)
  return q
 padd=temporal_gate(padd,14);gadd=temporal_gate(gadd,16)
 final=[]
 for v,p,g in zip(vclean,padd,gadd):
  q=v|p|g;q=cv2.morphologyEx(q.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))>0;final.append(q)
 areas=np.array([x.sum() for x in final],float);vareas=np.array([x.sum() for x in visual],float);adds=np.array([(q&~v).sum() for q,v in zip(final,visual)],float);removes=np.array([(v&~q).sum() for q,v in zip(final,visual)],float)
 tids=[dice(final[i],final[i-1]) for i in range(1,len(final))];jumps=np.abs(np.diff(areas))/np.maximum(1,areas[:-1]);gcover=[float((q&g).sum()/max(1,g.sum())) for q,g in zip(final,ag) if g.any()]
 metrics={"mean_visual_pixels":float(vareas.mean()),"mean_final_pixels":float(areas.mean()),"mean_added_ratio":float(np.mean(adds/np.maximum(1,vareas))),"mean_removed_ratio":float(np.mean(removes/np.maximum(1,vareas))),"mean_temporal_iou":float(np.mean(tids)) if tids else 1.,"p95_area_jump":float(np.percentile(jumps,95)) if len(jumps) else 0.,"mean_gripper_geometry_coverage":float(np.mean(gcover)) if gcover else 1.,"episode_shift_px":list(shift),"alignment_score":align,"alignment_zero_score":zero,"alignment_improvement":improvement,"arm_appearance_threshold_lab":ath,"gripper_appearance_threshold_lab":gth}
 flags=[];severe=[]
 if align<.30:flags.append("low_geometry_alignment")
 if metrics["mean_temporal_iou"]<.78:flags.append("low_temporal_consistency")
 if metrics["p95_area_jump"]>.42:flags.append("large_area_jump")
 if metrics["mean_removed_ratio"]>.12:flags.append("high_visual_pruning")
 if metrics["mean_added_ratio"]>.95:flags.append("high_geometry_addition")
 if metrics["mean_gripper_geometry_coverage"]<.58:flags.append("low_gripper_coverage")
 if align<.18 or metrics["mean_temporal_iou"]<.60 or metrics["p95_area_jump"]>.80:severe.append("unsafe_proxy")
 tier="quarantine" if severe else "review" if flags else "proxy_pass"
 h,w=frames[0].shape[:2];paths={"overlay":out/"review-hybrid-v4-green.mp4","mask":out/"hybrid-v4-binary-mask.mp4","gray":out/"hybrid-v4-masked-video-gray.mp4"};writers={k:enc(p,w,h,fps) for k,p in paths.items()}
 sample=set(np.linspace(0,len(frames)-1,6).round().astype(int));thumb=[]
 for i,(f,q) in enumerate(zip(frames,final)):
  ov=tint(f,q);gray=np.full_like(f,128);gray[q]=f[q];imgs={"overlay":ov,"mask":cv2.cvtColor(q.astype(np.uint8)*255,cv2.COLOR_GRAY2BGR),"gray":gray}
  for k,x in imgs.items():writers[k].stdin.write(x.tobytes())
  if i in sample:
   z=cv2.resize(ov,(640,360));cv2.putText(z,f"{item} frame {i}",(12,340),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2);thumb.append(z)
 for z in writers.values():
  z.stdin.close()
  if z.wait()!=0:raise RuntimeError(item+" ffmpeg")
 sheet=np.vstack([np.hstack(thumb[:2]),np.hstack(thumb[2:4]),np.hstack(thumb[4:6])]);cv2.imwrite(str(out/"review-keyframes.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
 rep={"schema_version":"task264-hybrid-v4.1-text-parts","state":"review_only_not_training_promoted","item":item,"split":"development" if item in DEV else "generalization_holdout","frames":len(frames),"fps":fps,"visual_source":str(source),"policy":{"per_video_tuning":False,"episode_level_shift":True,"max_shift_search_px":24,"parts":["panda","gripper","sam3-text-parts","visual-cable-boundary"],"occlusion_proxy":["adaptive_robot_appearance","RobotSeg","temporal_consistency"],"real_depth_available":False},"metrics":metrics,"quality":{"proxy_tier":tier,"flags":flags,"severe":severe},"limitations":["Proxy QC is not pixel ground truth.","No real depth; RGB appearance and time are occlusion proxies.","Text-part cable proposals are accepted only through connected fusion and segmented temporal tracking."],"outputs":{}}
 for k,p in paths.items():rep["outputs"][k]={"path":str(p),"bytes":p.stat().st_size,"sha256":sha(p)}
 kp=out/"review-keyframes.jpg";rep["outputs"]["keyframes"]={"path":str(kp),"bytes":kp.stat().st_size,"sha256":sha(kp)}
 (out/"report.json").write_text(json.dumps(rep,indent=2)+"\n");print(item,tier,flags,json.dumps(metrics),flush=True)
