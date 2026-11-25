#!/usr/bin/env python3
import argparse,av,gc,hashlib,json,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw
from transformers import Sam3TrackerVideoModel,Sam3TrackerVideoProcessor
SNAP="/data/task261/cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7"
KERNEL="/root/.cache/huggingface/hub/kernels--kernels-community--cv-utils/snapshots/10f56378d52ebbc0dceb8a97006a659706f35cd9/build/torch210-cxx11-cu126-x86_64-linux"
def dec(p,gray=False):
 c=av.open(str(p));a=[f.to_ndarray(format="gray" if gray else "rgb24") for f in c.decode(video=0)];c.close();return a
def write(p,frames,fps=15,gray=False):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);o=av.open(str(p),"w");s=o.add_stream("libx264",rate=fps);h,w=frames[0].shape[:2];s.width=w;s.height=h;s.pix_fmt="yuv420p";s.options={"crf":"15","preset":"medium"}
 for x in frames:
  if gray:x=np.repeat(x[:,:,None],3,2)
  for q in s.encode(av.VideoFrame.from_ndarray(x,format="rgb24")):o.mux(q)
 for q in s.encode():o.mux(q)
 o.close()
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def iou(a,b):
 u=np.logical_or(a,b).sum();return float(np.logical_and(a,b).sum()/u) if u else 1.
def overlay(fr,m,color):
 x=fr.astype(float).copy();x[m]=.52*x[m]+.48*np.array(color);return np.uint8(np.clip(x,0,255))
def warp(src,flow):
 h,w=src.shape;gx,gy=np.meshgrid(np.arange(w),np.arange(h));return cv2.remap(src.astype(np.uint8),(gx-flow[...,0]).astype(np.float32),(gy-flow[...,1]).astype(np.float32),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
def near_components(candidate,base,radius=25,min_area=12,max_area_ratio=.20):
 n,lab,stats,_=cv2.connectedComponentsWithStats(candidate.astype(np.uint8),8);near=cv2.dilate(base.astype(np.uint8),np.ones((radius*2+1,radius*2+1),np.uint8))>0;out=np.zeros_like(base)
 limit=max(64,int(base.sum()*max_area_ratio))
 for j in range(1,n):
  c=lab==j;area=int(stats[j,cv2.CC_STAT_AREA])
  if min_area<=area<=limit and np.logical_and(c,near).any():out|=c
 return out
def attached_text_add(candidate,base,radius=28,max_add_ratio=.18):
 n,lab,stats,_=cv2.connectedComponentsWithStats(candidate.astype(np.uint8),8)
 near=cv2.dilate(base.astype(np.uint8),np.ones((radius*2+1,radius*2+1),np.uint8))>0
 out=np.zeros_like(base);limit=max(512,int(base.sum()*max_add_ratio))
 for j in range(1,n):
  c=lab==j;area=int(stats[j,cv2.CC_STAT_AREA]);touch=int(np.logical_and(c,near).sum())
  add=np.logical_and(c,~base);added=int(add.sum())
  if area<12 or added<8 or added>limit:continue
  if touch>=max(24,int(area*.01)):out|=add
 return out
def bounds(aa,n):return [(a,0 if j==0 else (aa[j-1]+a)//2+1,n-1 if j==len(aa)-1 else (a+aa[j+1])//2) for j,a in enumerate(aa)]
def main():
 p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--robot",required=True);p.add_argument("--arm",required=True);p.add_argument("--gripper",required=True);p.add_argument("--text-parts",required=True);p.add_argument("--out",required=True);p.add_argument("--episode",required=True);p.add_argument("--window",type=int,default=90);a=p.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False);frames=dec(a.source);masks={k:[x>127 for x in dec(getattr(a,k),True)] for k in ["robot","arm","gripper","text_parts"]};n=len(frames)
 if any(len(v)!=n for v in masks.values()):raise RuntimeError("length mismatch")
 small=[cv2.resize(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),(320,180)) for x in frames]
 prevw=[None]*n;nextw=[None]*n
 for i in range(1,n):
  f=cv2.calcOpticalFlowFarneback(small[i-1],small[i],None,.5,3,21,3,5,1.2,0);f=cv2.resize(f,(1280,720))*4;prevw[i]=warp(masks["robot"][i-1],f)
 for i in range(n-1):
  f=cv2.calcOpticalFlowFarneback(small[i+1],small[i],None,.5,3,21,3,5,1.2,0);f=cv2.resize(f,(1280,720))*4;nextw[i]=warp(masks["robot"][i+1],f)
 pref=[];prestats=[]
 for i in range(n):
  r=masks["robot"][i];temporal=np.zeros_like(r)
  if prevw[i] is not None and nextw[i] is not None:temporal=np.logical_and(prevw[i],nextw[i])
  elif prevw[i] is not None:temporal=prevw[i]
  elif nextw[i] is not None:temporal=nextw[i]
  # temporal additions must be close to current robot and supported by a semantic category
  semantic=np.logical_or(masks["arm"][i],masks["gripper"][i])
  temporal_add=near_components(np.logical_and(temporal,semantic),r,35,8,.15)
  class_add=near_components(np.logical_and(semantic,temporal),r,25,8,.12)
  m=np.logical_or(r,np.logical_or(temporal_add,class_add))
  text_add=attached_text_add(masks["text_parts"][i],m)
  m=np.logical_or(m,text_add);pref.append(m)
  prestats.append({"frame":i,"robot_area":int(r.sum()),"prefused_area":int(m.sum()),"added":int(np.logical_and(m,~r).sum()),"text_added":int(text_add.sum())})
 # choose complete but stable anchors using prefused area and neighbor agreement
 anchors=[];anchor_detail=[]
 for lo in range(0,n,a.window):
  hi=min(n,lo+a.window);scores=[]
  areas=np.array([pref[i].sum() for i in range(lo,hi)]);med=float(np.median(areas))
  for i in range(lo,hi):
   agree=[] 
   if i>0:agree.append(iou(pref[i],pref[i-1]))
   if i+1<n:agree.append(iou(pref[i],pref[i+1]))
   consistency=float(np.mean(agree)) if agree else 1.
   coverage=min(float(areas[i-lo]/max(1,med)),1.25)
   center_penalty=abs(i-(lo+hi-1)/2)/max(1,hi-lo)
   scores.append((consistency+.25*coverage-.05*center_penalty,i))
  _,best=max(scores);anchors.append(best);anchor_detail.append({"lo":lo,"hi_exclusive":hi,"anchor":best,"score":max(scores)[0],"area":int(pref[best].sum())})
 pil=[Image.fromarray(x) for x in frames];sys.path.insert(0,KERNEL);import cv_utils
 import transformers.models.sam3_video.modeling_sam3_video as sm;sm.cv_utils_kernel=cv_utils
 model=Sam3TrackerVideoModel.from_pretrained(SNAP,local_files_only=True,torch_dtype=torch.bfloat16).to("cuda").eval();proc=Sam3TrackerVideoProcessor.from_pretrained(SNAP,local_files_only=True)
 track=[None]*n;segments=[]
 for anchor,lo,hi in bounds(anchors,n):
  t=time.time();sess=proc.init_video_session(video=pil,inference_device="cuda",inference_state_device="cpu",processing_device="cpu",video_storage_device="cpu",dtype=torch.bfloat16,max_vision_features_cache_size=1)
  proc.add_inputs_to_inference_session(sess,frame_idx=anchor,obj_ids=1,input_masks=pref[anchor].astype(np.uint8))
  for rev,dist in [(True,anchor-lo),(False,hi-anchor)]:
   for z in model.propagate_in_video_iterator(sess,start_frame_idx=anchor,max_frame_num_to_track=dist,reverse=rev,show_progress_bar=False):
    i=int(z.frame_idx)
    if lo<=i<=hi:
     q=proc.post_process_masks([z.pred_masks],original_sizes=[frames[i].shape[:2]],mask_threshold=0,binarize=True,max_hole_area=128,max_sprinkle_area=24)[0];track[i]=q[0,0].detach().cpu().numpy().astype(bool)
  segments.append({"anchor":anchor,"lo":lo,"hi":hi,"seconds":round(time.time()-t,3)});del sess;gc.collect();torch.cuda.empty_cache()
 if any(x is None for x in track):raise RuntimeError("missing tracker")
 final=[];decisions=[];prev=None
 for i,(r,pf,t) in enumerate(zip(masks["robot"],pref,track)):
  pa=max(1,pf.sum());ratio=t.sum()/pa;ov=iou(pf,t);ti=iou(prev,t) if prev is not None else 1.
  accept=t.any() and .55<=ratio<=1.5 and ov>=.52 and (prev is None or ti>=.40)
  chosen=t if accept else pf;final.append(chosen);prev=chosen;decisions.append({"frame":i,"choice":"sam3" if accept else "prefused_fallback","prefused_track_iou":ov,"area_ratio":float(ratio),"temporal_iou_candidate":ti})
 old=[overlay(frames[i],masks["robot"][i],(255,80,40)) for i in range(n)];pre=[overlay(frames[i],pref[i],(40,170,255)) for i in range(n)];new=[overlay(frames[i],final[i],(30,255,80)) for i in range(n)]
 write(out/"binary-mask.mp4",[np.uint8(x)*255 for x in final],gray=True);write(out/"masked-video-gray.mp4",[np.where(x[:,:,None],frames[i],128).astype(np.uint8) for i,x in enumerate(final)]);write(out/"review-overlay.mp4",new);write(out/"ab-side-by-side.mp4",[np.hstack([old[i],pre[i],new[i]]) for i in range(n)])
 fallback=[d["frame"] for d in decisions if d["choice"]!="sam3"];added=[x["added"] for x in prestats];bt=[iou(masks["robot"][i-1],masks["robot"][i]) for i in range(1,n)];ft=[iou(final[i-1],final[i]) for i in range(1,n)]
 # include lowest temporal transition in montage
 low=1+int(np.argmin(ft));inds=sorted(set([0,n//4,n//2,3*n//4,n-1,low]+fallback[:4]));W,H=400,225;can=Image.new("RGB",(W*4,32+H*len(inds)),(20,20,20));d=ImageDraw.Draw(can)
 for j,t in enumerate(["source","RobotSeg","class+flow","SAM3 final"]):d.text((j*W+8,9),t,fill="white")
 for row,i in enumerate(inds):
  for j,x in enumerate([frames[i],old[i],pre[i],new[i]]):can.paste(Image.fromarray(x).resize((W,H),Image.Resampling.LANCZOS),(j*W,32+row*H))
  d.text((8,40+row*H),f"frame {i} {decisions[i]['choice']}",fill="yellow",stroke_width=2,stroke_fill="black")
 can.save(out/"review-montage.jpg",quality=92)
 rep={"schema":"task264-multiclass-flow-sam3-text-parts-v1","state":"proposal_fused_not_final_target","episode":a.episode,"frames":n,"method":"RobotSeg robot+arm+gripper; SAM3 complete-robot and attached-cable text proposals; connected proximity filter; bidirectional optical-flow semantic consensus; stability-selected anchors; segmented bidirectional SAM3; fail-closed drift gate","anchors":anchor_detail,"segments":segments,"metrics":{"prefusion_frames_with_additions":sum(x>0 for x in added),"mean_added_pixels":float(np.mean(added)),"max_added_pixels":int(max(added)),"text_addition_frames":sum(x["text_added"]>0 for x in prestats),"mean_text_added_pixels":float(np.mean([x["text_added"] for x in prestats])),"max_text_added_pixels":int(max(x["text_added"] for x in prestats)),"sam3_selected_frames":n-len(fallback),"fallback_frames":len(fallback),"fallback_indices":fallback,"empty_frames":sum(not x.any() for x in final),"mean_robotseg_final_iou":float(np.mean([iou(r,f) for r,f in zip(masks["robot"],final)])),"robotseg_temporal_iou_mean":float(np.mean(bt)),"final_temporal_iou_mean":float(np.mean(ft)),"final_temporal_iou_min":float(np.min(ft)),"lowest_transition_frame":low},"prestats":prestats,"decisions":decisions,"outputs":{}}
 for name in ["binary-mask.mp4","masked-video-gray.mp4","review-overlay.mp4","ab-side-by-side.mp4","review-montage.jpg"]:rep["outputs"][name]={"bytes":(out/name).stat().st_size,"sha256":sha(out/name)}
 (out/"report.json").write_text(json.dumps(rep,indent=2)+"\n");print(json.dumps({"episode":a.episode,"frames":n,"metrics":rep["metrics"],"anchors":anchor_detail},indent=2))
if __name__=="__main__":main()
