#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,math,re,subprocess,sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
TASK_ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TASK_ROOT))
from src.pipeline.config import IMAGE_SEQUENCE_FPS,MAX_FRAMES,MIN_FRAMES,MIN_LOCAL_STATIC_FRACTION,MIN_PERSISTENT_COMPONENT_PIXELS,MIN_PERSISTENT_COMPONENT_SHARE,MIN_PLAYBACK_FPS,RAW_PREFIX,TASK_ID,TASK_NAME

DIGITS=re.compile(r"(\d+)(?!.*\d)")
DATASET_ORDER={"cdnet2014":0,"lasiesta":1,"sbm-rgbd":2,"bmc2012-synthetic":3}
def frame_number(path):
    m=DIGITS.search(path.stem)
    if not m: raise ValueError(f"no frame number: {path}")
    return int(m.group(1))
def numbered(paths,invalid_files):
    out={}
    for p in paths:
        m=DIGITS.search(p.stem)
        if not p.is_file() or not m: continue
        try:
            if p.stat().st_size<=0: raise ValueError("empty file")
            with Image.open(p) as image: image.verify()
        except Exception as exc:
            invalid_files.append({"path":str(p),"reason":f"undecodable image: {type(exc).__name__}"})
            continue
        out[int(m.group(1))]=str(p)
    return out
def contiguous(numbers):
    numbers=sorted(set(numbers)); out=[]
    if not numbers:return out
    a=b=numbers[0]
    for x in numbers[1:]:
        if x==b+1:b=x
        else:out.append((a,b));a=b=x
    out.append((a,b));return out
def balanced_ranges(start,end,minimum=MIN_FRAMES,maximum=MAX_FRAMES):
    n=end-start+1
    if n<minimum:return []
    k=math.ceil(n/maximum); base=n//k; extra=n%k; out=[]; cursor=start
    for i in range(k):
        size=base+(1 if i<extra else 0)
        if size<minimum or size>maximum: raise ValueError((start,end,size))
        out.append((cursor,cursor+size-1));cursor+=size
    assert cursor==end+1
    return out
def read_roi(path):
    values=[int(x) for x in path.read_text().split()]
    if len(values)<2: raise ValueError(f"bad ROI: {path}")
    return values[0],values[1]
def video_probe(path):
    d=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0","-show_entries","stream=avg_frame_rate,nb_read_frames","-of","json",str(path)],text=True))["streams"][0]
    n,den=d["avg_frame_rate"].split("/"); return int(d["nb_read_frames"]),float(n)/float(den)
@lru_cache(maxsize=None)
def video_geometry(path):
    d=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height","-of","json",str(path)],text=True))["streams"][0]
    return int(d["width"]),int(d["height"])
def mask_from_image(image,rule):
    if rule=="label255": return np.asarray(image.convert("L"))>=250
    if rule=="bmc_threshold": return np.asarray(image.convert("L"))>=128
    if rule=="lasiesta_colors":
        rgb=np.asarray(image.convert("RGB")); r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
        return ((r>=200)&(g<80)&(b<80))|((g>=200)&(r<80)&(b<80))|((r>=200)&(g>=200)&(b<80))|((r>=200)&(g>=200)&(b>=200))
    raise ValueError(f"unknown mask rule: {rule}")
def roi_spec(sequence,frame_size=None):
    path=sequence/"ROI.bmp"
    if not path.is_file() or path.stat().st_size<=0: raise ValueError(f"missing official ROI.bmp: {sequence}")
    with Image.open(path) as image:
        if frame_size is not None and image.size!=frame_size: image=image.resize(frame_size,Image.Resampling.NEAREST)
        valid=np.asarray(image.convert("L"))>=128
    ys,xs=np.where(valid)
    if not len(xs): raise ValueError(f"empty official ROI.bmp: {sequence}")
    x0,y0,x1,y1=int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)
    if (x1-x0)%2:
        if x1<valid.shape[1]: x1+=1
        else: x0-=1
    if (y1-y0)%2:
        if y1<valid.shape[0]: y1+=1
        else: y0-=1
    box=[x0,y0,x1,y1]
    crop=valid[box[1]:box[3],box[0]:box[2]]
    return {"roi_mask":str(path),"crop_box":box,"roi_valid_pixels":int(crop.sum()),"roi_bbox_pixels":int(crop.size),"roi_is_rectangular":bool(crop.all())}
def connected_components(mask):
    height,width=mask.shape; seen=np.zeros_like(mask,dtype=bool); components=[]
    for y,x in np.argwhere(mask):
        if seen[y,x]:continue
        stack=[(int(y),int(x))];seen[y,x]=True;pixels=[]
        while stack:
            cy,cx=stack.pop();pixels.append((cy,cx))
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    if dy==0 and dx==0:continue
                    ny,nx=cy+dy,cx+dx
                    if 0<=ny<height and 0<=nx<width and mask[ny,nx] and not seen[ny,nx]:
                        seen[ny,nx]=True;stack.append((ny,nx))
        components.append(pixels)
    return components
def persistent_component_audit(masks):
    union=np.logical_or.reduce(masks);intersection=np.logical_and.reduce(masks)
    median_area=float(np.median([int(mask.sum()) for mask in masks]));height,width=intersection.shape
    minimum_area=max(MIN_PERSISTENT_COMPONENT_PIXELS,int(round(median_area*0.01)));components=[]
    for pixels in connected_components(intersection):
        area=len(pixels)
        if area<minimum_area:continue
        ys=[pixel[0] for pixel in pixels];xs=[pixel[1] for pixel in pixels]
        y0,y1=min(ys),max(ys)+1;x0,x1=min(xs),max(xs)+1
        margin=max(3,int(round(max(y1-y0,x1-x0)*0.35)))
        ey0,ey1=max(0,y0-margin),min(height,y1+margin);ex0,ex1=max(0,x0-margin),min(width,x1+margin)
        share=area/max(median_area,1.0);local_static=area/max(int(union[ey0:ey1,ex0:ex1].sum()),1)
        unsupported=share>=MIN_PERSISTENT_COMPONENT_SHARE and local_static>=MIN_LOCAL_STATIC_FRACTION
        components.append({"area":area,"bbox_xyxy":[x0,y0,x1,y1],"share_of_median_foreground":round(share,8),"local_static_fraction":round(local_static,8),"unsupported_static":unsupported})
    return components
def mask_sequence_stats(masks,valid_pixels):
    positive_frames=sum(int(mask.any()) for mask in masks);foreground_pixels=sum(int(mask.sum()) for mask in masks)
    components=persistent_component_audit(masks)
    return {"positive_frames":positive_frames,"foreground_pixels":foreground_pixels,"valid_pixels":valid_pixels,"persistent_components":components,"unsupported_static_component_count":sum(int(component["unsupported_static"]) for component in components)}
def image_mask_stats(paths,rule,roi_mask=None,crop_box=None):
    roi=None; roi_size=None
    if roi_mask:
        with Image.open(paths[0]) as image: roi_size=image.size
        with Image.open(roi_mask) as image:
            if image.size!=roi_size: image=image.resize(roi_size,Image.Resampling.NEAREST)
            roi=np.asarray(image.convert("L"))>=128
        x0,y0,x1,y1=crop_box; roi=roi[y0:y1,x0:x1]
    masks=[];valid_pixels=0
    for path in paths:
        with Image.open(path) as image:
            if roi_size is not None and image.size!=roi_size:
                raise ValueError(f"mask geometry changes within clip: {path}")
            mask=mask_from_image(image,rule)
        if roi is not None:
            x0,y0,x1,y1=crop_box; mask=mask[y0:y1,x0:x1]&roi; denominator=int(roi.sum())
        else: denominator=int(mask.size)
        masks.append(mask);valid_pixels+=denominator
    return mask_sequence_stats(masks,valid_pixels)
def video_mask_stats(path,start,count,rule):
    width,height=video_geometry(path); frame_bytes=width*height
    proc=subprocess.Popen(["ffmpeg","-v","error","-i",path,"-vf",f"select='between(n,{start},{start+count-1})'","-vsync","0","-f","rawvideo","-pix_fmt","gray","-"],stdout=subprocess.PIPE)
    masks=[]
    try:
        for _ in range(count):
            raw=proc.stdout.read(frame_bytes)
            if len(raw)!=frame_bytes: raise ValueError(f"short mask video decode: {path}")
            masks.append((np.frombuffer(raw,dtype=np.uint8).reshape(height,width)>=128).copy())
    finally:
        proc.stdout.close()
        if proc.wait()!=0: raise RuntimeError(f"ffmpeg mask decoder failed: {path}")
    return mask_sequence_stats(masks,frame_bytes*count)
def add_image_runs(records,inputs,masks,ranges,base):
    common=set(inputs)&set(masks)
    for ra,rb in ranges:
        for a,b in contiguous(x for x in common if ra<=x<=rb):
            for start,end in balanced_ranges(a,b):
                r=dict(base); r.update(adapter="images",fps=IMAGE_SEQUENCE_FPS,
                    input_frames=[inputs[x] for x in range(start,end+1)],
                    mask_frames=[masks[x] for x in range(start,end+1)],
                    source_frame_start=start,source_frame_end=end,
                    num_frames=end-start+1,start=start-1)
                records.append(r)
def scan_cdnet(root,records,exclusions,invalid_files):
    base=root/"cdnet2014"/"dataset"
    for roi in sorted(base.glob("*/*/temporalROI.txt")):
        seq=roi.parent; category=seq.parent.name; name=seq.name
        if category.lower()=="thermal":
            exclusions.append({"dataset":"cdnet2014","source":f"{category}/{name}","reason":"thermal-only, Task_395 requires RGB"});continue
        inputs=numbered((seq/"input").glob("*"),invalid_files); masks=numbered((seq/"groundtruth").glob("*"),invalid_files)
        a,b=read_roi(roi)
        common=[x for x in set(inputs)&set(masks) if a<=x<=b]
        if len(common)<MIN_FRAMES:
            exclusions.append({"dataset":"cdnet2014","source":f"{category}/{name}","reason":"fewer than 24 aligned GT frames"});continue
        with Image.open(inputs[min(common)]) as image: frame_size=image.size
        try: official_roi=roi_spec(seq,frame_size)
        except Exception as exc:
            exclusions.append({"dataset":"cdnet2014","source":f"{category}/{name}","reason":str(exc)});continue
        base_rec={"dataset":"cdnet2014","split":"public-temporal-roi","source_sample_id":f"{category}/{name}","source_uri":RAW_PREFIX+"archives/cdnet2014/dataset2014.zip","category":category,"dataset_kind":"real","mask_rule":"label255",**official_roi}
        add_image_runs(records,inputs,masks,[(a,b)],base_rec)
def dominant_stride_groups(numbers):
    numbers=sorted(set(numbers))
    if len(numbers)<2:return []
    diffs=Counter(b-a for a,b in zip(numbers,numbers[1:]) if b>a)
    stride=sorted(diffs.items(),key=lambda item:(-item[1],item[0]))[0][0]
    groups=[]; current=[numbers[0]]
    for x in numbers[1:]:
        if x-current[-1]==stride:current.append(x)
        else:
            groups.append((current,stride));current=[x]
    groups.append((current,stride))
    return groups
def add_sampled_groups(records,inputs,masks,groups,base):
    for numbers,stride in groups:
        if len(numbers)<MIN_FRAMES:continue
        for ia,ib in balanced_ranges(0,len(numbers)-1):
            chosen=numbers[ia:ib+1]; r=dict(base)
            r.update(adapter="images",fps=IMAGE_SEQUENCE_FPS/stride,
                input_frames=[inputs[x] for x in chosen],
                mask_frames=[masks[x] for x in chosen],
                source_frame_start=chosen[0],source_frame_end=chosen[-1],
                source_sampling_stride=stride,num_frames=len(chosen),start=chosen[0]-1)
            records.append(r)
def scan_sbm(root,records,exclusions,invalid_files):
    base=root/"sbm-rgbd"
    for roi in sorted(base.glob("*/*/*/temporalROI.txt")):
        if "__MACOSX" in roi.parts: continue
        seq=roi.parent; category=seq.parent.name; name=seq.name
        inputs=numbered((seq/"input").glob("*"),invalid_files); masks=numbered((seq/"groundtruth").glob("*"),invalid_files)
        a,b=read_roi(roi); common=sorted(x for x in set(inputs)&set(masks) if a<=x<=b)
        groups=dominant_stride_groups(common)
        if not any(len(g)>=MIN_FRAMES for g,_ in groups):
            exclusions.append({"dataset":"sbm-rgbd","source":f"{category}/{name}","reason":"no uniform public-GT sampling run of at least 24 annotated frames"});continue
        with Image.open(inputs[common[0]]) as image: frame_size=image.size
        try: official_roi=roi_spec(seq,frame_size)
        except Exception as exc:
            exclusions.append({"dataset":"sbm-rgbd","source":f"{category}/{name}","reason":str(exc)});continue
        base_rec={"dataset":"sbm-rgbd","split":"public-rgb-groundtruth-sampled","source_sample_id":f"{category}/{name}","source_uri":RAW_PREFIX+f"archives/sbm-rgbd/{category}.zip","category":category,"dataset_kind":"real","mask_rule":"label255",**official_roi}
        add_sampled_groups(records,inputs,masks,groups,base_rec)
def scan_lasiesta(root,records,exclusions,invalid_files):
    base=root/"lasiesta"
    for outer in sorted(p for p in base.iterdir() if p.is_dir()):
        name=outer.name; image_dir=outer/name; gt_dir=outer/f"{name}-GT"
        if not image_dir.is_dir() or not gt_dir.is_dir():
            exclusions.append({"dataset":"lasiesta","source":name,"reason":"missing image or GT directory"});continue
        inputs=numbered(image_dir.glob("*.bmp"),invalid_files); masks=numbered(gt_dir.glob("*.png"),invalid_files); common=sorted(set(inputs)&set(masks))
        runs=contiguous(common)
        if not any(b-a+1>=MIN_FRAMES for a,b in runs):
            exclusions.append({"dataset":"lasiesta","source":name,"reason":"no contiguous aligned GT run of 24 frames"});continue
        category="_".join(name.split("_")[:2])
        base_rec={"dataset":"lasiesta","split":"fully-annotated","source_sample_id":name,"source_uri":RAW_PREFIX+f"archives/lasiesta/{name}.rar","category":category,"dataset_kind":"real","mask_rule":"lasiesta_colors"}
        add_image_runs(records,inputs,masks,runs,base_rec)
def scan_bmc(root,records,exclusions,invalid_files):
    base=root/"bmc2012"
    for kind in ("synth1","synth2"):
        for video in sorted((base/kind).rglob("*.mp4")):
            if video.stem.endswith("_gt"):continue
            mask=video.with_name(video.stem+"_gt.mp4")
            if not mask.exists():
                exclusions.append({"dataset":"bmc2012-synthetic","source":video.name,"reason":"paired GT video missing"});continue
            n,fps=video_probe(video); m,_=video_probe(mask); n=min(n,m)
            for start,end in balanced_ranges(1,n):
                records.append({"dataset":"bmc2012-synthetic","split":kind,"source_sample_id":video.stem,"source_uri":RAW_PREFIX+f"archives/bmc2012/bmc_{kind}.zip","category":kind,"dataset_kind":"synthetic","mask_rule":"bmc_threshold","adapter":"videos","input_video":str(video),"mask_video":str(mask),"fps":fps,"start":start-1,"source_frame_start":start,"source_frame_end":end,"num_frames":end-start+1})
    real=base/"bmc_real"/"real"
    for directory in sorted(real.glob("Video_*")):
        if not directory.is_dir():continue
        imgs=numbered(directory.rglob("Img_*.bmp"),invalid_files); masks=numbered(directory.rglob("Mask_*.bmp"),invalid_files); runs=contiguous(set(imgs)&set(masks))
        eligible=[(a,b) for a,b in runs if b-a+1>=MIN_FRAMES]
        if not eligible:
            exclusions.append({"dataset":"bmc2012-real","source":directory.name,"reason":"official real-video GT consists only of sparse bursts shorter than 24 contiguous frames; no temporal interpolation"})
        else:
            base_rec={"dataset":"bmc2012-real","split":"sparse-public-gt","source_sample_id":directory.name,"source_uri":RAW_PREFIX+"archives/bmc2012/bmc_real.zip","category":"real","dataset_kind":"real","mask_rule":"bmc_threshold"}
            add_image_runs(records,imgs,masks,eligible,base_rec)
def enforce_quality(records,exclusions):
    kept=[]
    for record in records:
        source=f"{record['source_sample_id']}:{record['source_frame_start']}-{record['source_frame_end']}"
        if float(record["fps"])<MIN_PLAYBACK_FPS:
            exclusions.append({"dataset":record["dataset"],"source":source,"reason":f"declared playback FPS below {MIN_PLAYBACK_FPS:g}"})
            continue
        try:
            if record["adapter"]=="images":
                stats=image_mask_stats(record["mask_frames"],record["mask_rule"],record.get("roi_mask"),record.get("crop_box"))
            elif record["adapter"]=="videos":
                stats=video_mask_stats(record["mask_video"],int(record["start"]),int(record["num_frames"]),record["mask_rule"])
            else: raise ValueError(f"unknown adapter: {record['adapter']}")
        except Exception as exc:
            exclusions.append({"dataset":record["dataset"],"source":source,"reason":f"mask quality scan failed: {type(exc).__name__}: {exc}"})
            continue
        positive_frames=stats["positive_frames"];foreground_pixels=stats["foreground_pixels"];valid_pixels=stats["valid_pixels"]
        if positive_frames==0:
            exclusions.append({"dataset":record["dataset"],"source":source,"reason":"zero accepted foreground frames"})
            continue
        if stats["unsupported_static_component_count"]>0:
            exclusions.append({"dataset":record["dataset"],"source":source,"reason":"unsupported static foreground component without observable in-clip motion","component_count":stats["unsupported_static_component_count"],"components":[component for component in stats["persistent_components"] if component["unsupported_static"]]})
            continue
        record["positive_frames"]=int(positive_frames)
        record["foreground_pixels"]=int(foreground_pixels)
        record["valid_pixels"]=int(valid_pixels)
        record["positive_frame_ratio"]=round(positive_frames/int(record["num_frames"]),8)
        record["foreground_fraction_of_valid_pixels"]=round(foreground_pixels/valid_pixels,10)
        record["observable_motion_policy"]="no persistent foreground component may remain unsupported by visible in-clip mask motion"
        record["persistent_component_count"]=len(stats["persistent_components"])
        record["unsupported_static_component_count"]=0
        kept.append(record)
    return kept
def main():
    p=argparse.ArgumentParser();p.add_argument("--source-root",required=True);p.add_argument("--output",required=True);p.add_argument("--report",required=True);a=p.parse_args()
    records=[]; exclusions=[]; invalid_files=[]; root=Path(a.source_root)
    scan_cdnet(root,records,exclusions,invalid_files);scan_lasiesta(root,records,exclusions,invalid_files);scan_sbm(root,records,exclusions,invalid_files);scan_bmc(root,records,exclusions,invalid_files)
    records=enforce_quality(records,exclusions)
    records.sort(key=lambda r:(DATASET_ORDER.get(r["dataset"],99),r["category"],r["source_sample_id"],r["source_frame_start"]))
    for i,r in enumerate(records):
        r["sample_id"]=f"{TASK_ID}_{TASK_NAME}_{i:09d}"
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in records))
    by_dataset=Counter(r["dataset"] for r in records);frames=Counter()
    for r in records:frames[r["dataset"]]+=r["num_frames"]
    reasons=Counter(e["reason"].split(":",1)[0] for e in exclusions)
    report={"schema":"task395-source-inventory/3","sample_count":len(records),"frame_count":sum(frames.values()),"samples_by_dataset":dict(sorted(by_dataset.items())),"frames_by_dataset":dict(sorted(frames.items())),"sequence_count":len({(r["dataset"],r["source_sample_id"]) for r in records}),"max_frames":MAX_FRAMES,"min_frames":MIN_FRAMES,"minimum_playback_fps":MIN_PLAYBACK_FPS,"observable_motion_thresholds":{"minimum_persistent_component_pixels":MIN_PERSISTENT_COMPONENT_PIXELS,"minimum_persistent_component_share":MIN_PERSISTENT_COMPONENT_SHARE,"minimum_local_static_fraction":MIN_LOCAL_STATIC_FRACTION},"all_samples_24_to_81":all(MIN_FRAMES<=r["num_frames"]<=MAX_FRAMES for r in records),"all_samples_have_foreground":all(r["positive_frames"]>0 for r in records),"all_samples_meet_minimum_fps":all(r["fps"]>=MIN_PLAYBACK_FPS for r in records),"all_samples_have_no_unsupported_static_components":all(r["unsupported_static_component_count"]==0 for r in records),"invalid_file_count":len(invalid_files),"invalid_files":invalid_files,"exclusion_reasons":dict(sorted(reasons.items())),"exclusions":exclusions}
    Path(a.report).write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
