#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
TASK_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TASK_ROOT)); sys.path.insert(0,str(TASK_ROOT/"core"))
from src.pipeline.config import ALPHA,GREEN_RGB,PIPELINE_NAME,PIPELINE_VERSION,PROMPT,TASK_ID,TASK_NAME
from base import assert_clean_worktree,validate_metadata

def ffprobe(path):
    data=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=codec_name,width,height,avg_frame_rate,nb_frames","-of","json",str(path)],text=True))["streams"][0]
    n,d=data["avg_frame_rate"].split("/"); data["fps"]=float(n)/float(d); data["num_frames"]=int(data["nb_frames"]); return data

def mask_from_image(mask,rule):
    if rule in {"label255","bmc_threshold"}:
        gray=np.asarray(mask.convert("L")); return gray >= (250 if rule=="label255" else 128)
    if rule=="lasiesta_colors":
        rgb=np.asarray(mask.convert("RGB")); r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
        return ((r>=200)&(g<80)&(b<80))|((g>=200)&(r<80)&(b<80))|((r>=200)&(g>=200)&(b<80))|((r>=200)&(g>=200)&(b>=200))
    raise ValueError(f"unknown mask rule: {rule}")

def image_stream(paths):
    for path in paths:
        with Image.open(path) as image: yield image.copy()

def video_stream(path,start,count,mode):
    p=ffprobe(Path(path)); channels=3 if mode=="RGB" else 1; pix="rgb24" if channels==3 else "gray"
    proc=subprocess.Popen(["ffmpeg","-v","error","-i",path,"-vf",f"select='between(n,{start},{start+count-1})'","-vsync","0","-f","rawvideo","-pix_fmt",pix,"-"],stdout=subprocess.PIPE)
    size=p["width"]*p["height"]*channels
    try:
        for _ in range(count):
            raw=proc.stdout.read(size)
            if len(raw)!=size: raise ValueError(f"short video decode: {path}")
            yield Image.frombytes(mode,(p["width"],p["height"]),raw)
    finally:
        proc.stdout.close()
        if proc.wait()!=0: raise RuntimeError(f"ffmpeg decoder failed: {path}")

def encode_frames(frames,masks,out_input,out_target,fps,rule,roi_mask_path=None,crop_box=None):
    first=next(frames,None); first_mask=next(masks,None)
    if first is None or first_mask is None: raise ValueError("empty frame stream")
    first=first.convert("RGB"); source_w,source_h=first.size
    roi_full=None
    if roi_mask_path:
        if not crop_box or len(crop_box)!=4: raise ValueError("ROI mask requires a four-value crop_box")
        with Image.open(roi_mask_path) as roi_image:
            if roi_image.size!=(source_w,source_h): roi_image=roi_image.resize((source_w,source_h),Image.Resampling.NEAREST)
            roi_full=np.asarray(roi_image.convert("L"))>=128
        x0,y0,x1,y1=map(int,crop_box)
        if not (0<=x0<x1<=source_w and 0<=y0<y1<=source_h): raise ValueError("crop_box exceeds source geometry")
        w,h=x1-x0,y1-y0
    else:
        x0,y0,x1,y1=0,0,source_w,source_h; w,h=source_w,source_h
    if w%2 or h%2: raise ValueError("output geometry must be even for yuv420p")
    enc=[]
    for path in (out_input,out_target):
        enc.append(subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}","-r",f"{fps:.8f}","-i","-","-an","-c:v","libx264","-preset","medium","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(path)],stdin=subprocess.PIPE))
    green=np.asarray(GREEN_RGB,dtype=np.float32); count=0
    def emit(image,mask_image):
        nonlocal count
        image=image.convert("RGB")
        if image.size!=(source_w,source_h): raise ValueError("input geometry changes within clip")
        if mask_image.size!=(source_w,source_h): mask_image=mask_image.resize((source_w,source_h),Image.Resampling.NEAREST)
        rgb=np.asarray(image,dtype=np.uint8)[y0:y1,x0:x1].copy()
        mask=mask_from_image(mask_image,rule)[y0:y1,x0:x1]
        if roi_full is not None:
            valid=roi_full[y0:y1,x0:x1]
            rgb[~valid]=0
            mask=mask&valid
        target=rgb.copy()
        if mask.any():
            target[mask]=np.clip(np.rint(rgb[mask].astype(np.float32)*(1.0-ALPHA)+green*ALPHA),0,255).astype(np.uint8)
        enc[0].stdin.write(rgb.tobytes()); enc[1].stdin.write(target.tobytes()); count+=1
    emit(first,first_mask); sentinel=object()
    while True:
        image=next(frames,sentinel); mask_image=next(masks,sentinel)
        if image is sentinel and mask_image is sentinel: break
        if image is sentinel or mask_image is sentinel: raise ValueError("input/mask frame count mismatch")
        emit(image,mask_image)
    for proc in enc:
        proc.stdin.close()
        if proc.wait()!=0: raise RuntimeError("ffmpeg encoder failed")
    return w,h,count

def canonical_json(v): return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def load_ids(path): return None if not path else {x.strip() for x in Path(path).read_text().splitlines() if x.strip()}

def generate(record,output,commit,resume):
    sample_id=record["sample_id"]; destination=output/sample_id
    canonical={"input_video.mp4","target_video.mp4","prompt.txt","metadata.json"}
    if destination.exists():
        if resume and {p.name for p in destination.iterdir()}==canonical: return
        raise FileExistsError(f"refusing to overwrite {destination}")
    output.mkdir(parents=True,exist_ok=True); temporary=Path(tempfile.mkdtemp(prefix=f".{sample_id}.",dir=output))
    try:
        if record["adapter"]=="images":
            frames=image_stream(record["input_frames"]); masks=image_stream(record["mask_frames"])
        elif record["adapter"]=="videos":
            frames=video_stream(record["input_video"],record["start"],record["num_frames"],"RGB")
            masks=video_stream(record["mask_video"],record["start"],record["num_frames"],"L")
        else: raise ValueError(f"unknown adapter: {record['adapter']}")
        w,h,count=encode_frames(iter(frames),iter(masks),temporary/"input_video.mp4",temporary/"target_video.mp4",float(record["fps"]),record["mask_rule"],record.get("roi_mask"),record.get("crop_box"))
        if count!=int(record["num_frames"]): raise ValueError("generated frame count differs from inventory")
        source={"dataset":record["dataset"],"split":record["split"],"sample_id":record["source_sample_id"],"uri":record["source_uri"]}
        optional={"prompt":PROMPT,"source_category":record["category"],"source_frame_start":int(record["source_frame_start"]),"source_frame_end":int(record["source_frame_end"]),"source_sampling_stride":int(record.get("source_sampling_stride",1)),"dataset_kind":record["dataset_kind"],"mask_policy":record["mask_rule"],"overlay_alpha":ALPHA,"overlay_rgb":GREEN_RGB,"positive_frames":int(record["positive_frames"]),"positive_frame_ratio":float(record["positive_frame_ratio"]),"foreground_pixels":int(record["foreground_pixels"]),"valid_pixels":int(record["valid_pixels"]),"foreground_fraction_of_valid_pixels":float(record["foreground_fraction_of_valid_pixels"]),"observable_motion_policy":record["observable_motion_policy"],"persistent_component_count":int(record["persistent_component_count"]),"unsupported_static_component_count":int(record["unsupported_static_component_count"])}
        if record.get("roi_mask"):
            optional.update({"official_roi_policy":"crop_to_even_roi_bbox_and_black_outside_roi","source_crop_xyxy":list(map(int,record["crop_box"])),"roi_valid_pixels_per_frame":int(record["roi_valid_pixels"]),"roi_bbox_pixels_per_frame":int(record["roi_bbox_pixels"]),"roi_is_rectangular":bool(record["roi_is_rectangular"])})
        metadata={"schema_version":"1.2","sample_id":sample_id,"task":{"id":TASK_ID,"name":TASK_NAME,"modality":"v2v"},"source":source,"media":{"input":{"file":"input_video.mp4","width":w,"height":h,"fps":float(record["fps"]),"num_frames":count},"target":{"file":"target_video.mp4","width":w,"height":h,"fps":float(record["fps"]),"num_frames":count}},"pipeline":{"name":PIPELINE_NAME,"version":PIPELINE_VERSION,"commit":commit},"optional":optional,"identity":{"sample_fingerprint":""}}
        logical={"task":metadata["task"],"source":source,"optional":optional}
        metadata["identity"]["sample_fingerprint"]=hashlib.sha256(canonical_json(logical).encode()).hexdigest()
        validate_metadata(metadata,sample_id=sample_id,expected_commit=commit,require_1_2=True)
        (temporary/"prompt.txt").write_text(PROMPT+"\n")
        (temporary/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n")
        for role in ("input","target"):
            media=ffprobe(temporary/f"{role}_video.mp4")
            if (media["width"],media["height"],media["num_frames"])!=(w,h,count): raise ValueError(f"{role} media verification failed")
        os.rename(temporary,destination)
    except Exception:
        shutil.rmtree(temporary,ignore_errors=True); raise

def main():
    p=argparse.ArgumentParser(); p.add_argument("--inventory",required=True); p.add_argument("--output",required=True); p.add_argument("--commit",required=True); p.add_argument("--sample-list"); p.add_argument("--resume",action="store_true"); p.add_argument("--allow-dirty-smoke",action="store_true"); a=p.parse_args()
    if len(a.commit)!=40 or any(c not in "0123456789abcdef" for c in a.commit): raise SystemExit("--commit must be a full lowercase Git SHA")
    if not a.allow_dirty_smoke: assert_clean_worktree(TASK_ROOT.parents[2])
    selected=load_ids(a.sample_list); records=[json.loads(x) for x in Path(a.inventory).read_text().splitlines() if x]
    for r in records:
        if selected is None or r["sample_id"] in selected: generate(r,Path(a.output),a.commit,a.resume)
if __name__=="__main__": main()
