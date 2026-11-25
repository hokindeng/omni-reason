#!/usr/bin/env python3
"""Build Task 695 candidates from Task 297's audited publisher-event metadata."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

TASK_PREFIX="Task_695_gaze_conditioned_egocentric_interaction_continuation"
PARTICIPANT_SPLITS={**{f"P{i:02d}":"train" for i in range(1,8)},"P08":"validation","P09":"test"}

def sha(path:Path)->str: return hashlib.sha256(path.read_bytes()).hexdigest()

def load_gaze(path:Path)->dict[int,list|None]:
    with path.open(encoding="utf-8") as f:
        return {int(r["frame_index"]):r.get("gaze_centre_in_pixels") for r in map(json.loads,f)}

def valid_gaze(found:dict[int,list|None],start:int,end:int)->bool:
    return all(isinstance(found.get(i),list) and len(found[i])==2 and 0<=found[i][0]<1408 and 0<=found[i][1]<1408 for i in range(start,end))

def main():
    p=argparse.ArgumentParser(); p.add_argument("--task297-metadata-root",type=Path,required=True); p.add_argument("--gaze-root",type=Path,required=True); p.add_argument("--source-versions",type=Path,required=True); p.add_argument("--output",type=Path,required=True); a=p.parse_args()
    versions=json.loads(a.source_versions.read_text()); raw=[]; excluded={}; gaze_cache={}
    for mp in sorted(a.task297_metadata_root.glob("*/metadata.json")):
        d=json.loads(mp.read_text()); e=d["optional"]["event"]; w=d["optional"]["source_window"]
        uri=d["source"]["uri"]; vid=uri.rsplit('/',1)[-1].removesuffix('.mp4'); pid=vid.split('-',1)[0]
        pf=int(e["primed_frame"]); it=int(e["interaction_frame"]); mode=e["event_name"]
        reason=None
        if mode not in {"pickup","placement"}: reason="mode"
        elif pf<119: reason="history"
        elif pf+120>=int(w["source_video_num_frames"]): reason="future"
        elif not 15<=it-pf<=120: reason="delay"
        gp=a.gaze_root/pid/vid/"framewise_info.jsonl"
        if reason is None and not gp.is_file(): reason="missing_gaze_file"
        if reason is None and vid not in gaze_cache: gaze_cache[vid]=(load_gaze(gp),sha(gp))
        if reason is None and not valid_gaze(gaze_cache[vid][0],pf-119,pf+1): reason="invalid_gaze_window"
        if reason:
            excluded[reason]=excluded.get(reason,0)+1; continue
        raw.append((pid,vid,pf,it,mode,d["source"]["sample_id"],uri,versions[uri],gp,gaze_cache[vid][1]))
    raw.sort(key=lambda r:(r[0],r[1],r[2],r[3],r[4],r[5]))
    rows=[]
    for i,(pid,vid,pf,it,mode,eid,uri,ver,gp,gh) in enumerate(raw):
        rows.append({"index":i,"sample_id":f"{TASK_PREFIX}_{i:09d}","participant_id":pid,"video_id":vid,"mode":mode,"primed_frame":pf,"interaction_frame":it,"event_id":eid,"split":PARTICIPANT_SPLITS[pid],"source_uri":uri,"source_version_id":ver,"gaze_metadata_member":f"{pid}/{vid}/framewise_info.jsonl","gaze_metadata_sha256":gh})
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    out={"schema_version":"task695-candidate-inventory/1","inventory_digest":digest,"candidate_count":len(rows),"split_counts":{s:sum(r['split']==s for r in rows) for s in ('train','validation','test')},"mode_counts":{m:sum(r['mode']==m for r in rows) for m in ('pickup','placement')},"exclusions":excluded,"candidates":rows}
    a.output.write_text(json.dumps(out,indent=2)+"\n"); print(json.dumps({k:out[k] for k in ('inventory_digest','candidate_count','split_counts','mode_counts','exclusions')},indent=2))
if __name__=="__main__": main()
