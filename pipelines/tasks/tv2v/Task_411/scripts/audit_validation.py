#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core import validate_metadata
from src.pipeline.config import PROMPT,TASK_ID,TASK_NAME
from src.pipeline.pipeline import local_color,local_track_map,validate_codec

def psnr(a,b):
    mse=float(np.mean((a.astype(np.float32)-b.astype(np.float32))**2));return 99.0 if mse==0 else 10*np.log10(255*255/mse)
def render(frame,labels,mapping):
    from src.pipeline.pipeline import cv2
    out=frame.copy();h,w=out.shape[:2]
    for label in labels:
        box=label.get("box2d")
        if box is None:continue
        idx=mapping[json.dumps(label["id"],sort_keys=True)];color=local_color(idx);x1=max(0,min(w-1,round(box["x1"])));x2=max(0,min(w-1,round(box["x2"])));y1=max(0,min(h-1,round(box["y1"])));y2=max(0,min(h-1,round(box["y2"])));cv2.rectangle(out,(x1,y1),(x2,y2),color,2,cv2.LINE_AA);ocr=label.get("ocr");text=f"TXT-{idx:02d}"+(f" | {ocr}" if isinstance(ocr,str) and ocr.strip() else "");(tw,th),base=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.42,1);ty=max(th+3,y1-3);cv2.rectangle(out,(x1,max(0,ty-th-3)),(min(w-1,x1+tw+4),min(h-1,ty+base+2)),color,-1);cv2.putText(out,text,(x1+2,ty),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1,cv2.LINE_AA)
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--videos",type=Path,required=True);p.add_argument("--annotations",type=Path,required=True);p.add_argument("--candidate-manifest",type=Path,required=True);p.add_argument("--output-root",type=Path,required=True);p.add_argument("--commit",required=True);p.add_argument("--sample-ids",required=True);p.add_argument("--report",type=Path,required=True);a=p.parse_args();manifest=json.loads(a.candidate_manifest.read_text());cands=manifest["candidates"]
    for n,c in enumerate(cands):c["candidate_ordinal"]=n
    by={c["sample_id"]:c for c in cands};anns=json.loads(a.annotations.read_text());rows=[]
    for legacy in a.sample_ids.split(","):
        c=by[legacy];sid=f"{TASK_ID}_{TASK_NAME}_{c['candidate_ordinal']:09d}";root=a.output_root/sid
        if {x.name for x in root.iterdir()}!={"input_video.mp4","target_video.mp4","prompt.txt","metadata.json"}:raise ValueError("Data Unit is not exact four-file TV2V")
        md=json.loads((root/"metadata.json").read_text());validate_metadata(md,sample_id=sid,expected_commit=a.commit);text=json.dumps(md).lower();prompt=(root/"prompt.txt").read_text().strip()
        if prompt!=PROMPT or any(x in prompt.lower() for x in ("official annotation","official ocr","official track")):raise ValueError("Prompt leakage")
        if any(x in text for x in ("official_track_id","official_track_ids","nonnull_transcription_labels","null_transcription_labels","positive")):raise ValueError("Metadata GT leakage")
        mapping=local_track_map(c,anns)
        if mapping!=local_track_map(c,anns):raise ValueError("local mapping nondeterministic")
        src=cv2.VideoCapture(str(a.videos/f'{c["source_video_id"]}.mp4'));inp=cv2.VideoCapture(str(root/"input_video.mp4"));tgt=cv2.VideoCapture(str(root/"target_video.mp4"));fps=float(src.get(cv2.CAP_PROP_FPS));validate_codec(root/"input_video.mp4",fps);validate_codec(root/"target_video.mp4",fps);src.set(cv2.CAP_PROP_POS_FRAMES,c["start_frame"]-1);ins=[];outs=[];empty=[]
        for fid in range(c["start_frame"],c["end_frame"]+1):
            so,s=src.read();io,i=inp.read();to,t=tgt.read();labels=(anns[c["source_video_id"]].get(str(fid)) or {}).get("labels") or []
            if not(so and io and to):raise ValueError("early decode")
            ins.append(psnr(i,s));outs.append(psnr(t,render(s,labels,mapping)))
            if not labels:empty.append(psnr(t,s))
        if inp.read()[0] or tgt.read()[0]:raise ValueError("more than 81 frames")
        for cap in (src,inp,tgt):cap.release()
        if min(ins)<34 or min(outs)<30 or (empty and min(empty)<30):raise ValueError("hidden GT alignment failed")
        rows.append({"sample_id":sid,"local_track_count":len(mapping),"minimum_input_psnr":min(ins),"minimum_target_psnr":min(outs),"minimum_absent_frame_psnr":min(empty) if empty else None,"status":"PASS"})
    report={"schema":"task411-tv2v-validation-audit/1","status":"PASS","candidate_count":len(cands),"candidate_manifest_sha256":manifest["manifest_sha256"],"sample_count":len(rows),"checks":{"exact_four_file_units":True,"no_reference":True,"prompt_metadata_gt_leakage":False,"deterministic_local_identity":True,"hidden_gt_alignment":True,"strict_h264_81_frames":True},"results":rows};a.report.write_text(json.dumps(report,indent=2)+"\n");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
