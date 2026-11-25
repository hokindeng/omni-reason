from __future__ import annotations

import json, os, shutil, subprocess, tempfile
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from .config import DATASET, FRAMES, PIPELINE_VERSION, PROMPTS, TASK_ID, TASK_NAME
from .media import load_gaze, render_pair, sha256_file, validate_media
from .models import Candidate

FILES={"input_video.mp4","target_video.mp4","prompt.txt","metadata.json"}


def load_inventory(path: Path, gaze_root: Path) -> tuple[dict,list[Candidate]]:
    d=json.loads(path.read_text()); rows=d["candidates"]
    c=[Candidate.from_dict(x,gaze_root) for x in rows]
    if [x.index for x in c]!=list(range(len(c))): raise ValueError("candidate indexes are not continuous")
    if len({x.sample_id for x in c})!=len(c): raise ValueError("duplicate sample id")
    return d,c


def resolve_source(candidate: Candidate) -> str:
    uri=candidate.source_uri
    if uri.startswith("s3://"):
        bucket_key=uri.removeprefix("s3://").split("/",1)
        head=subprocess.run(["aws","s3api","head-object","--bucket",bucket_key[0],"--key",bucket_key[1],"--query","VersionId","--output","text"],check=True,capture_output=True,text=True).stdout.strip()
        if head!=candidate.source_version_id: raise ValueError("current source video VersionId differs from the frozen candidate")
        p=subprocess.run(["aws","s3","presign",uri,"--expires-in","3600"],check=True,capture_output=True,text=True)
        return p.stdout.strip()
    return uri


def metadata(candidate: Candidate, commit: str, inp, tgt) -> dict[str,Any]:
    start=candidate.primed_frame-(FRAMES-1)
    m={
      "schema_version":"1.2","sample_id":candidate.sample_id,
      "task":{"id":TASK_ID,"name":TASK_NAME,"modality":"v2v"},
      "source":{"dataset":DATASET,"split":candidate.split,"sample_id":candidate.event_id,"uri":candidate.source_uri},
      "media":{"input":inp.metadata("input_video.mp4"),"target":tgt.metadata("target_video.mp4")},
      "pipeline":{"name":TASK_NAME,"version":PIPELINE_VERSION,"commit":commit},
      "optional":{
        "participant_id":candidate.participant_id,"video_id":candidate.video_id,"interaction_mode":candidate.mode,
        "primed_frame":candidate.primed_frame,"interaction_frame":candidate.interaction_frame,
        "input_source_range":{"start_inclusive":start,"end_exclusive":candidate.primed_frame+1},
        "target_source_range":{"start_inclusive":candidate.primed_frame+1,"end_exclusive":candidate.primed_frame+1+FRAMES},
        "gaze_metadata_sha256":candidate.gaze_metadata_sha256,"source_video_version_id":candidate.source_version_id,
      },"identity":{"sample_fingerprint":""}}
    m["identity"]["sample_fingerprint"]=compute_sample_fingerprint(m); return m


def validate_packet(root: Path,c:Candidate,commit:str) -> dict:
    if {p.name for p in root.iterdir()}!=FILES: raise ValueError("sample does not contain exactly four canonical files")
    if (root/"prompt.txt").read_text()!=PROMPTS[c.mode]: raise ValueError("Prompt mismatch")
    if sha256_file(c.gaze_metadata_path)!=c.gaze_metadata_sha256: raise ValueError("gaze metadata SHA-256 mismatch")
    start=c.primed_frame-(FRAMES-1); load_gaze(c.gaze_metadata_path,start,c.primed_frame+1)
    m=json.loads((root/"metadata.json").read_text()); validate_metadata(m,sample_id=c.sample_id,expected_commit=commit,require_1_2=True)
    inp=validate_media(root/"input_video.mp4"); tgt=validate_media(root/"target_video.mp4")
    if m!=metadata(c,commit,inp,tgt): raise ValueError("metadata does not match frozen candidate and actual media")
    return {"sample_id":c.sample_id,"status":"PASS","files":{n:{"bytes":(root/n).stat().st_size,"sha256":sha256_file(root/n)} for n in sorted(FILES)}}


def generate_one(c:Candidate,out:Path,commit:str) -> dict:
    dst=out/c.sample_id
    if dst.exists(): return {"state":"verified-existing",**validate_packet(dst,c,commit)}
    if sha256_file(c.gaze_metadata_path)!=c.gaze_metadata_sha256: raise ValueError("gaze metadata SHA-256 mismatch")
    start=c.primed_frame-(FRAMES-1); gaze=load_gaze(c.gaze_metadata_path,start,c.primed_frame+1)
    out.mkdir(parents=True,exist_ok=True); tmp=Path(tempfile.mkdtemp(prefix=f".{c.sample_id}.",dir=out))
    try:
      render_pair(resolve_source(c),start,gaze,tmp/"input_video.mp4",tmp/"target_video.mp4")
      (tmp/"prompt.txt").write_text(PROMPTS[c.mode])
      inp=validate_media(tmp/"input_video.mp4"); tgt=validate_media(tmp/"target_video.mp4")
      (tmp/"metadata.json").write_text(json.dumps(metadata(c,commit,inp,tgt),indent=2)+"\n")
      result=validate_packet(tmp,c,commit); os.replace(tmp,dst); return {"state":"generated",**result}
    except BaseException:
      shutil.rmtree(tmp,ignore_errors=True); raise


def generate(repository:Path,inventory:Path,gaze_root:Path,output:Path,indexes:list[int]|None,formal:bool) -> dict:
    d,c=load_inventory(inventory,gaze_root); commit=resolve_clean_commit(repository) if formal else subprocess.run(["git","rev-parse","HEAD"],cwd=repository,check=True,capture_output=True,text=True).stdout.strip()
    selected=c if not indexes else [c[i] for i in indexes]
    results=[generate_one(x,output,commit) for x in selected]
    return {"schema_version":"task695-generation-audit/1","pipeline_commit":commit,"candidate_inventory_digest":d["inventory_digest"],"selected_count":len(selected),"results":results,"status":"PASS"}
