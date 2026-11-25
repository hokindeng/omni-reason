#!/usr/bin/env python3
"""Generate development previews or clean-commit formal local samples; never uploads."""
import argparse,hashlib,json,os,pathlib,shutil,sys
TASK=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(TASK))
from src.pipeline import config as C
from src.pipeline.source import Sources,inspect_scene
from src.pipeline.render import decode_video,raster_frame,encode_video,audit_output,code_digest,decode_yuv_video,composite_native_yuv
from core.base import resolve_clean_commit,validate_metadata,compute_sample_fingerprint

def positive(value):
    n=int(value)
    if n<1:raise argparse.ArgumentTypeError("must be a positive integer")
    return n
p=argparse.ArgumentParser()
p.add_argument("--source-root",type=pathlib.Path,default=pathlib.Path(os.getenv("TASK505_SOURCE_ROOT","data/source-archives")))
p.add_argument("--video-root",type=pathlib.Path,default=pathlib.Path(os.getenv("TASK505_VIDEO_ROOT","data/source-videos")))
p.add_argument("--census",type=pathlib.Path,default=pathlib.Path("data/census/summary.json"))
p.add_argument("--output",type=pathlib.Path,default=pathlib.Path("output"))
p.add_argument("--num-samples",type=positive)
p.add_argument("--selection",type=pathlib.Path)
p.add_argument("--development",action="store_true")
p.add_argument("--raw-uri")
args=p.parse_args()
census=json.loads(args.census.read_text())
if census["counts"]["seen"]!=15000:raise SystemExit("complete source census required")
census_path=args.census.parent/"census.jsonl"
if hashlib.sha256(census_path.read_bytes()).hexdigest()!=census["census_sha256"]:raise SystemExit("census identity mismatch")
census_rows={r["scene"]:r for r in map(json.loads,census_path.read_text().splitlines())}
video_sources={r["scene_id"]:r for r in json.loads((args.video_root/"source-video-members.json").read_text())}
ids=census["accepted_scene_ids"]
if args.selection:
    selection=json.loads(args.selection.read_text())
    selected=selection["scene_ids"]
    if len(set(selected))!=len(selected) or not set(selected)<=set(ids):raise SystemExit("invalid sealed selection")
    ids=selected
if args.num_samples:ids=ids[:args.num_samples]
if not ids:raise SystemExit("empty accepted population")
commit=None
if not args.development:
    if not args.raw_uri or not args.raw_uri.startswith("s3://"):raise SystemExit("verified Raw S3 URI required")
    commit=resolve_clean_commit(TASK.parents[2])
sources=Sources(args.source_root);prompt=(TASK/"prompt.txt").read_bytes();digest=code_digest(TASK)
args.output.mkdir(parents=True,exist_ok=True)
journal=args.output/"run-journal.jsonl"
totals={"generated":0,"skipped":0}
for sid in ids:
    a,b,identities=sources.scene(sid);admission,masks=inspect_scene(a,b,retain_masks=True)
    if not admission["accepted"]:raise ValueError(admission)
    if identities!=census_rows[sid]["source_members"]:raise ValueError("source differs from census")
    name=f"{C.TASK_ID}_{C.TASK_NAME}_{sid:09d}"
    destination=args.output/name;partial=args.output/(name+".partial")
    video=args.video_root/f"video_{sid:05d}.mp4"
    vh=hashlib.sha256(video.read_bytes()).hexdigest()
    if vh!=video_sources[sid]["sha256"] or video.stat().st_size!=video_sources[sid]["bytes"]:raise ValueError("video source manifest mismatch")
    identity={"scene_id":sid,"source_members":identities,"video_sha256":vh,
              "prompt_sha256":hashlib.sha256(prompt).hexdigest(),"code_digest":digest,"commit":commit}
    record=args.output/(name+".receipt.json")
    if destination.exists():
        if not record.exists():raise ValueError("existing sample has no trusted local receipt")
        receipt=json.loads(record.read_text())
        if receipt["identity"]!=identity:raise ValueError("resume identity mismatch")
        if {f.name for f in destination.iterdir()}!=set(receipt["files"]):raise ValueError("resume package mismatch")
        for file,facts in receipt["files"].items():
            blob=(destination/file).read_bytes()
            if len(blob)!=facts["bytes"] or hashlib.sha256(blob).hexdigest()!=facts["sha256"]:
                raise ValueError("resume payload mismatch")
        totals["skipped"]+=1;print("SKIPPED",sid,flush=True);continue
    if partial.exists() or record.exists():raise ValueError("partial/receipt collision; preserve and inspect")
    frames=decode_video(video)
    partial.mkdir();shutil.copyfile(video,partial/"input_video.mp4")
    if a["collision"]:
        native=decode_yuv_video(video)
        encode_video(partial/"target_video.mp4",(composite_native_yuv(native[f],*raster_frame(frames[f],f,a,masks)) for f in range(C.FRAMES)))
    else:shutil.copyfile(video,partial/"target_video.mp4")
    (partial/"prompt.txt").write_bytes(prompt)
    audit=audit_output(partial/"input_video.mp4",partial/"target_video.mp4",a,masks)
    stable={"scene_index":sid,"annotation_members":identities,
        "video_sha256":vh,"collisions":[{"frame":e["frame_id"],"object_ids":e["object_ids"]} for e in a["collision"]],
        "objects":a["object_property"]}
    if args.development:
        metadata={"record_type":"task505-development-preview/1","formal_sample":False,
          "task_id":C.TASK_ID,"scene_id":sid,"source":stable,"code_digest":digest,
          "pipeline_commit":None,"human_gate_pass":False}
    else:
        metadata={"schema_version":"1.2","sample_id":name,
         "task":{"id":C.TASK_ID,"name":C.TASK_NAME,"modality":"v2v"},
         "source":{"dataset":"CLEVRER","split":admission["split"],"sample_id":f"video_{sid:05d}","uri":args.raw_uri},
         "media":{role:{"file":f"{role}_video.mp4","width":C.WIDTH,"height":C.HEIGHT,
             "fps":float(C.FPS),"num_frames":C.FRAMES} for role in ("input","target")},
         "pipeline":{"name":C.TASK_NAME,"version":C.VERSION,"commit":commit},
         "optional":stable,"identity":{"sample_fingerprint":""}}
        metadata["identity"]["sample_fingerprint"]=compute_sample_fingerprint(metadata)
        validate_metadata(metadata,sample_id=name,expected_commit=commit,require_1_2=True)
    (partial/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n")
    files={f.name:{"bytes":f.stat().st_size,"sha256":hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(partial.iterdir())}
    if set(files)!={"input_video.mp4","target_video.mp4","prompt.txt","metadata.json"}:raise ValueError("four-file package")
    partial.rename(destination)
    receipt={"identity":identity,"files":files,"admission":admission,"audit":audit}
    with record.open("x") as f:json.dump(receipt,f,indent=2);f.write("\n")
    with journal.open("a") as f:f.write(json.dumps({"scene":sid,"action":"generated","sample":name})+"\n")
    totals["generated"]+=1;print("GENERATED",sid,json.dumps(audit),flush=True)
print(json.dumps(totals))
