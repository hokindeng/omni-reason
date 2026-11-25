#!/usr/bin/env python3
"""Single-episode paired-view generation; no state-derived overlays."""
import argparse, hashlib, json, re, shutil, subprocess, sys, tempfile
from pathlib import Path
import h5py
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT))
from src.pipeline.config import *
from src.pipeline.identity import canonical_digest, hdf5_member_sha256, sha256_file, write_json_create_only
from src.pipeline.media import decode_window, encode_h264_create_only, count_video
from src.pipeline.geometry import native_size
from core.sample import FILES, fingerprint, verify_existing, commit_sample

def transform_identity():
    files={p.relative_to(ROOT).as_posix():sha256_file(p) for folder in ("core","src","scripts","design")
           for p in sorted((ROOT/folder).rglob("*")) if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py",".json")}
    return canonical_digest(files)

def generate_one(sample, *, snapshot, output, selection, commit, inventory_uri, inventory_version):
    paths={k:snapshot/sample[k] for k in ("hdf5_path","agent_video_path","eye_video_path")}
    for k,h in (("hdf5_path","hdf5_sha256"),("agent_video_path","agent_video_sha256"),("eye_video_path","eye_video_sha256")):
        if sha256_file(paths[k])!=sample[h]: raise ValueError("source hash drift: "+k)
    indices=list(range(sample["start_frame"],sample["start_frame"]+FRAME_COUNT))
    if indices!=sample["frame_indices"]: raise ValueError("nonconsecutive selection")
    if len(set(sample["stream_lengths"].values()))!=1 or indices[-1]>=sample["stream_lengths"]["hdf5"]:
        raise ValueError("pairing boundary/length mismatch")
    with h5py.File(paths["hdf5_path"],"r") as f:
        if hdf5_member_sha256(f[sample["hdf5_member"]])!=sample["hdf5_member_sha256"]:
            raise ValueError("member hash mismatch")
    ident={"commit":commit,"transform_digest":transform_identity(),
        "selection_digest":selection["selection_digest"],"sample":sample,
        "revision":SOURCE_REVISION, "prompt_sha256":hashlib.sha256((PROMPT+"\n").encode()).hexdigest(),
        "inventory_uri":inventory_uri,"inventory_version":inventory_version}
    dest=output/sample["sample_id"]
    if dest.exists():
        if verify_existing(dest,ident): return "resumed"
        raise FileExistsError("incomplete or drifted canonical sample: "+str(dest))
    output.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix="."+sample["sample_id"]+".",dir=output))
    try:
        input_frames,input_hashes,input_meta=decode_window(paths["agent_video_path"],indices[0],FRAME_COUNT)
        target_frames,target_hashes,target_meta=decode_window(paths["eye_video_path"],indices[0],FRAME_COUNT)
        for meta,stream in ((input_meta,"agentview_rgb"),(target_meta,"eye_in_hand_rgb")):
            if tuple(meta["size"])!=native_size(sample["subset"],stream) or abs(meta["fps"]-FPS)>0.001:
                raise ValueError("unexpected source geometry/timing")
        encode_h264_create_only(input_frames,temp/"input_video.mp4",FPS,FRAME_COUNT)
        encode_h264_create_only(target_frames,temp/"target_video.mp4",FPS,FRAME_COUNT)
        decoded,decoded_sha,_=decode_window(temp/"target_video.mp4",0,1)
        (temp/"reference").mkdir()
        with (temp/REFERENCE_PATH).open("xb") as f:
            decoded[0].save(f,format="PNG",optimize=False,compress_level=9)
        with (temp/"prompt.txt").open("x",encoding="utf-8",newline="\n") as f: f.write(PROMPT+"\n")
        for video in ("input_video.mp4","target_video.mp4"):
            info=count_video(temp/video)
            if info["num_frames"]!=FRAME_COUNT or abs(info["fps"]-FPS)>0.001: raise ValueError("encoded timing drift")
        media={role:{"file":role+"_video.mp4","width":meta["size"][0],"height":meta["size"][1],"fps":FPS,"num_frames":FRAME_COUNT}
               for role,meta in (("input",input_meta),("target",target_meta))}
        optional={"generation_identity":ident,"publisher_revision":SOURCE_REVISION,
            "subset":sample["subset"],"episode":sample["episode_key"],
            "publisher_pairing_basis":sample['pairing_basis'],
            "hdf5":{"path":sample["hdf5_path"],"sha256":sample["hdf5_sha256"],
                    "member":sample["hdf5_member"],"member_sha256":sample["hdf5_member_sha256"]},
            "stream_lengths":sample["stream_lengths"],"frame_indices":indices,
            "route_identity":{"input_stream":"agentview_rgb","target_stream":"eye_in_hand_rgb",
                "input_source_frame_sha256":input_hashes,"target_source_frame_sha256":target_hashes,
                "frame_indices":indices,"no_resampling":True,"no_overlay":True,"no_resize":True},
            "reference_identity":{"kind":"exact-first-decoded-target-frame","target_frame_offset":0,
                "source_frame_index":indices[0],"decoded_rgb_sha256":decoded_sha[0],
                "intentional_first_frame_disclosure":True,"future_target_frames_included":False},
            "evaluation":{"excluded_target_offsets":[0],"scored_target_offsets":list(range(1,81)),
                "split_group":sample["episode_key"]},
            "target_identity":{"kind":"publisher-simulator-eye-in-hand-rgb",
                "fixed_overhead_camera":False,"model_prediction":False,"physical_sensor_gt":False},
            "hidden_state_model_input":False,"force_overlay":False,
            "payload_sha256":{r:sha256_file(temp/r) for r in ("input_video.mp4","target_video.mp4","prompt.txt")}}
        metadata={"schema_version":"1.0","sample_id":sample["sample_id"],
            "task":{"id":TASK_ID,"name":TASK_NAME,"modality":"rv2v"},
            "source":{"dataset":DATASET,"split":sample["subset"],"sample_id":sample["episode_key"],
                      "uri":inventory_uri+"#"+sample["episode_key"]},
            "media":media,"reference":{"directory":"reference","assets":[{"path":REFERENCE_PATH,
                "mime_type":"image/png","bytes":(temp/REFERENCE_PATH).stat().st_size,
                "sha256":sha256_file(temp/REFERENCE_PATH),"properties":{"width":decoded[0].width,"height":decoded[0].height}}]},
            "pipeline":{"name":TASK_NAME,"version":"4.0.0","commit":commit},
            "optional":optional,"identity":{"sample_fingerprint":""}}
        metadata["identity"]["sample_fingerprint"]=fingerprint(metadata)
        write_json_create_only(temp/"metadata.json",metadata,sort_keys=False)
        commit_sample(temp,dest)
        return "created"
    finally:
        shutil.rmtree(temp)

def main():
    p=argparse.ArgumentParser()
    for key in ("snapshot","output","selection"): p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--commit-proof",type=Path)
    p.add_argument("--limit",type=int)
    p.add_argument("--inventory-uri",required=True)
    p.add_argument("--inventory-version",required=True)
    a=p.parse_args()
    if a.commit_proof:
        from core.commit_archive import verify_archive
        verify_archive(REPO,a.commit,a.commit_proof)
    else:
        head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()
        dirty=subprocess.check_output(["git","status","--porcelain","--untracked-files=all"],cwd=REPO,text=True).strip()
        if head!=a.commit or dirty: raise ValueError("formal generation requires clean exact HEAD")
    selection=json.loads(a.selection.read_text())
    basis={k:v for k,v in selection.items() if k!="selection_digest"}
    if canonical_digest(basis)!=selection["selection_digest"]: raise ValueError("selection digest mismatch")
    if a.limit is not None and a.limit<1: raise ValueError("limit must be positive")
    actions=[generate_one(s,snapshot=a.snapshot,output=a.output,selection=selection,commit=a.commit,
             inventory_uri=a.inventory_uri,inventory_version=a.inventory_version) for s in selection["samples"][:a.limit]]
    print(json.dumps({"created":actions.count("created"),"resumed":actions.count("resumed"),"sample_count":len(actions)}))
if __name__=="__main__": main()
