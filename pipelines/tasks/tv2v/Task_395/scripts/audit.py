#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,subprocess,sys
from pathlib import Path
TASK_ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(TASK_ROOT/"core"))
from base import validate_metadata_set
CANONICAL={"input_video.mp4","target_video.mp4","prompt.txt","metadata.json"}
def probe(path):
    s=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=codec_name,width,height,avg_frame_rate,nb_frames","-of","json",str(path)],text=True))["streams"][0]
    n,d=s["avg_frame_rate"].split("/"); return s["codec_name"],int(s["width"]),int(s["height"]),float(n)/float(d),int(s["nb_frames"])
def main():
    p=argparse.ArgumentParser(); p.add_argument("--root",required=True); p.add_argument("--commit",required=True); p.add_argument("--report"); a=p.parse_args(); root=Path(a.root); samples=sorted(x for x in root.iterdir() if x.is_dir() and not x.name.startswith(".")); errors=[]
    for sample in samples:
        names={x.name for x in sample.iterdir()}
        if names!=CANONICAL: errors.append(f"{sample.name}: files={sorted(names)}"); continue
        i,t=probe(sample/"input_video.mp4"),probe(sample/"target_video.mp4")
        if i!=t: errors.append(f"{sample.name}: media mismatch {i} != {t}")
        if i[0]!="h264": errors.append(f"{sample.name}: codec {i[0]}")
        if not 24<=i[4]<=81: errors.append(f"{sample.name}: frames {i[4]}")
        if i[1]%2 or i[2]%2: errors.append(f"{sample.name}: geometry must be even, got {i[1]}x{i[2]}")
        if i[3]<5.0: errors.append(f"{sample.name}: fps {i[3]} below 5")
        metadata=json.loads((sample/"metadata.json").read_text())
        optional=metadata.get("optional",{})
        if int(optional.get("positive_frames",0))<=0: errors.append(f"{sample.name}: no accepted foreground frames")
        if int(optional.get("unsupported_static_component_count",-1))!=0: errors.append(f"{sample.name}: unsupported static foreground component or missing observable-motion audit")
        if optional.get("official_roi_policy") and "source_crop_xyxy" not in optional:
            errors.append(f"{sample.name}: ROI policy missing source_crop_xyxy")
    meta=validate_metadata_set([s/"metadata.json" for s in samples],expected_commit=a.commit,require_1_2=True)
    report={"schema":"task395-audit/1","sample_count":len(samples),"metadata":meta,"errors":errors,"valid":not errors}; text=json.dumps(report,indent=2)+"\n"
    if a.report: Path(a.report).write_text(text)
    print(text,end="")
    if errors: raise SystemExit(1)
if __name__=="__main__": main()
