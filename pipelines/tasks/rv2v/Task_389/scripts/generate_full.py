"""Deterministic RV2V Full materializer for Task 389.

This producer only materializes the already frozen 2,500 sample IDs.  It never
encodes media: input/target bytes are copied verbatim from the immutable TV2V
Final staging.  The same code is used for smoke and Full runs; a manifest and
resume journal make interrupted runs safe to resume.
"""
from __future__ import annotations
import argparse, hashlib, json, shutil, subprocess, tempfile
from pathlib import Path
from typing import Any
from rv2v_metadata import build_metadata

TASK = "Task_389"
NAME = "multi_person_keyframe_action_snapshot_visualization"
ROOT = Path(__file__).resolve().parents[1]
APPROVED_MANIFEST_SHA256 = "7d60f9d885583d6fc57354cc8d03513d6fd4ded587df602ac0f13939d38e2a13"
VOCAB = """MOVEMENT
- BEND/BOW
- CROUCH/KNEEL
- DANCE
- FALL DOWN
- GET UP
- JUMP/LEAP
- LIE/SLEEP
- RUN/JOG
- SIT
- STAND
- WALK

OBJECT MANIPULATION
- ANSWER PHONE
- HOLDING OBJECT
- CATCH OBJECT
- CHOP
- CLINK GLASS
- CLOSE
- COOK
- CUT
- DRESS/PUT ON CLOTHING
- DRINK
- DRIVE
- EAT
- ENTER
- EXTRACT
- HIT OBJECT
- KICK OBJECT
- LIFT/PICK UP
- OPEN
- PAINT
- PLAY BOARD GAME
- PLAY MUSICAL INSTRUMENT
- PLAY WITH PETS
- POINT TO OBJECT
- PRESS
- PULL OBJECT
- PUSH OBJECT
- PUT DOWN
- READ
- RIDE
- SMOKE
- STIR
- TAKE A PHOTO
- TEXT/LOOK AT CELLPHONE
- THROW
- TOUCHING OBJECT
- TURN
- WORK ON COMPUTER
- WRITE

PERSON INTERACTION
- FIGHT/HIT PERSON
- GIVING OBJECT
- GRAB PERSON
- HAND CLAP
- HANDSHAKE
- HAND WAVE
- HUG
- KICK PERSON
- KISS
- LIFT PERSON
- PLAY WITH KIDS
- PUSH PERSON
- TAKING OBJECT

Display only strong-visual actions. Excluded weak-visual action IDs: 37, 61, 74, 77, 79, 80.
"""

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def load_metadata(root: Path) -> list[tuple[Path, dict[str, Any]]]:
    rows=[]
    for d in root.iterdir():
        p=d / "metadata.json"
        if p.is_file():
            m=json.loads(p.read_text(encoding="utf-8"))
            if m.get("sample_id", "").startswith(f"{TASK}_"):
                rows.append((d,m))
    rows.sort(key=lambda x: int(x[1].get("optional",{}).get("canonical_sample_index", 0)))
    if len(rows) != 2500:
        raise ValueError(f"expected frozen 2500 metadata rows, found {len(rows)}")
    indices=[m.get("optional",{}).get("canonical_sample_index") for _,m in rows]
    if len(set(indices)) != 2500 or any(not isinstance(x,int) for x in indices):
        raise ValueError("canonical_sample_index is not a unique frozen selection")
    return rows

def prompt_for(m: dict[str,Any]) -> str:
    anns=[a for a in m.get("optional",{}).get("frame_annotations",[]) if a.get("official_keyframe_timestamp") is not None]
    frames=[int(a["frame_index"]) for a in anns]
    times=[round(float(a["frame_index"])/12.0,3) for a in anns]
    n=int(m.get("optional",{}).get("focal_person_count",2))
    people="/".join(f"P{i}" for i in range(1,n+1))
    return (f"For this 81-frame clip at 12 FPS, focal_identity_frame.png identifies the focal people as {people}. "
            f"action_vocabulary.txt defines the supported strong-visual action labels. "
            f"output_layout_template.png defines the fixed target layout and display format. "
            f"Update frames {frames}, corresponding to local times {times} seconds. Only at these update frames, "
            f"locate the referenced focal people from the Input RGB, draw their bounding boxes, determine "
            f"their visible supported actions from the Input RGB, and update the persistent right-side snapshot dashboard. "
            "Between update frames, show no bounding boxes and keep the most recent dashboard snapshot. "
            "If no supported strong-visual action is visible for a focal person, display 'NO STRONG-VISUAL LABEL'. "
            "Do not interpolate boxes, actions, or identity between update frames, and do not add people not identified in focal_identity_frame.png.")

def frozen_manifest(meta_root: Path, out: Path) -> Path:
    rows=load_metadata(meta_root); entries=[]
    for d,m in rows:
        entries.append({"canonical_sample_index":m["optional"]["canonical_sample_index"],"sample_id":m["sample_id"],"source":m.get("source",{}),"metadata_sha256":sha(d/"metadata.json"),"split":m.get("source",{}).get("split")})
    payload={"schema":"rv2v-task389-full-selection/1","task_id":TASK,"task_name":NAME,"count":2500,"train":1830,"val":670,"order":"canonical_sample_index ascending","samples":entries}
    p=out/"frozen_full_manifest.json"; p.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"); return p

def materialize_one(d: Path, m: dict[str,Any], media_root: Path, out: Path, ffmpeg: str, producing_commit: str, reference_root: Path|None=None) -> None:
    sid=m["sample_id"]; src=media_root/sid; dst=out/sid; dst.mkdir(parents=True,exist_ok=True); (dst/"reference").mkdir(exist_ok=True)
    for fn in ("input_video.mp4","target_video.mp4"):
        s=src/fn
        if not s.is_file(): raise FileNotFoundError(f"{sid}: immutable media missing: {s}")
        shutil.copyfile(s,dst/fn)
    (dst/"prompt.txt").write_text(prompt_for(m)+"\n",encoding="utf-8")
    (dst/"reference/action_vocabulary.txt").write_text(VOCAB,encoding="utf-8")
    # Generic layout is deterministic and contains no sample answer.
    layout=ROOT/"reference/output_layout_template.png"
    if layout.is_file():
        shutil.copyfile(layout,dst/"reference/output_layout_template.png")
    else:
        from PIL import Image, ImageDraw
        canvas=Image.new("RGB",(1280,720),(24,29,38)); draw=ImageDraw.Draw(canvas)
        draw.rectangle((24,24,874,696),outline=(130,140,155),width=3); draw.text((48,42),"VIDEO AREA",fill="white")
        draw.rectangle((900,24,1256,696),fill=(37,44,56),outline=(160,170,185),width=3); draw.text((930,42),"SNAPSHOT DASHBOARD",fill="white")
        for i in range(3):
            y=96+i*190; draw.rectangle((924,y,1232,y+172),outline=(70,210,150),width=2); draw.text((944,y+14),f"P{i+1}",fill="white"); draw.rectangle((944,y+48,1080,y+142),outline=(130,140,155),width=2); draw.text((1098,y+60),"ACTION",fill="white"); draw.text((1098,y+96),"+N",fill="white")
        draw.text((48,665),"Example layout only - generic placeholders",fill=(210,215,220)); canvas.save(dst/"reference/output_layout_template.png",format="PNG",optimize=False)
    anns=[a for a in m.get("optional",{}).get("frame_annotations",[]) if a.get("official_keyframe_timestamp") is not None]
    people=int(m.get("optional",{}).get("focal_person_count",2)); first=next((a for a in anns if len(a.get("focal_boxes",[]))>=people),None)
    if first is None: raise ValueError(f"{sid}: no identity frame covers all focal people")
    with tempfile.TemporaryDirectory() as td:
        frame=Path(td)/"frame.png"; idx=int(first["frame_index"])
        if reference_root is not None and (reference_root/sid/"reference/focal_identity_frame.png").is_file():
            shutil.copyfile(reference_root/sid/"reference/focal_identity_frame.png",dst/"reference/focal_identity_frame.png")
            frame=None
        else:
            if not Path(ffmpeg).exists() and shutil.which(ffmpeg) is None: raise FileNotFoundError(f"ffmpeg executable not found: {ffmpeg}")
            subprocess.run([ffmpeg,"-hide_banner","-loglevel","error","-i",str(dst/"target_video.mp4"),"-vf",f"select=eq(n\\,{idx})","-frames:v","1","-y",str(frame)],check=True)
        if frame is not None:
            from PIL import Image
            im=Image.open(frame).convert("RGB"); c=m.get("optional",{}).get("source_canvas",{}); w,h=int(c["width"]),int(c["height"])
            im.crop((0,0,w,h)).save(dst/"reference/focal_identity_frame.png",format="PNG",optimize=False)
    refs=[]
    for fn,mime in (("focal_identity_frame.png","image/png"),("output_layout_template.png","image/png"),("action_vocabulary.txt","text/plain")):
        p=dst/"reference"/fn
        properties={}
        if mime == "image/png":
            from PIL import Image
            with Image.open(p) as image:
                properties={"width":image.width,"height":image.height}
        refs.append({"path":"reference/"+fn,"mime_type":mime,"bytes":p.stat().st_size,"sha256":sha(p),"properties":properties})
    nm=build_metadata(
        m,
        producing_commit=producing_commit,
        pipeline_name=NAME,
        pipeline_version="full-1.0.1",
        reference_assets=refs,
        identity_reference_frame_index=idx,
    )
    (dst/"metadata.json").write_text(json.dumps(nm,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--metadata-root",type=Path,required=True); ap.add_argument("--media-root",type=Path,required=True); ap.add_argument("--staging",type=Path,required=True); ap.add_argument("--approved-manifest",type=Path,required=True); ap.add_argument("--producing-commit",required=True); ap.add_argument("--smoke",type=int); ap.add_argument("--sample-ids",type=Path); ap.add_argument("--reference-root",type=Path); ap.add_argument("--ffmpeg",default="ffmpeg"); args=ap.parse_args()
    args.staging.mkdir(parents=True,exist_ok=True)
    manifest=args.approved_manifest
    if sha(manifest) != APPROVED_MANIFEST_SHA256:
        raise SystemExit(f"approved frozen manifest SHA mismatch: {sha(manifest)}")
    # Preserve the authoritative bytes; never re-serialize this manifest on a
    # different platform (CRLF/LF changes would alter its identity).
    shutil.copyfile(manifest, args.staging/"frozen_full_manifest.json")
    frozen=json.loads(manifest.read_text(encoding="utf-8"))
    if frozen.get("count") != 2500 or len(frozen.get("samples",[])) != 2500:
        raise SystemExit("approved frozen manifest is not the 2500-sample cohort")
    rows=load_metadata(args.metadata_root)
    by_id={m["sample_id"]:(d,m) for d,m in rows}
    manifest_ids=[x["sample_id"] for x in frozen["samples"]]
    if set(manifest_ids) != set(by_id): raise SystemExit("metadata sample IDs differ from approved frozen manifest")
    rows=[by_id[sid] for sid in manifest_ids]
    if args.sample_ids:
        wanted={x.strip() for x in args.sample_ids.read_text(encoding="utf-8").splitlines() if x.strip()}; selected=[(d,m) for d,m in rows if m["sample_id"] in wanted]
        if len(selected)!=len(wanted): raise ValueError("sample-ids contains IDs absent from frozen metadata")
    else:
        selected=rows[:args.smoke] if args.smoke else rows
    journal=args.staging/"resume.json"; done=set(json.loads(journal.read_text()).get("completed",[])) if journal.exists() else set()
    for d,m in selected:
        if m["sample_id"] in done: continue
        materialize_one(d,m,args.media_root,args.staging/"samples",args.ffmpeg,args.producing_commit,args.reference_root); done.add(m["sample_id"])
        journal.write_text(json.dumps({"schema":"rv2v-task389-resume/1","manifest":sha(manifest),"completed":sorted(done)},indent=2)+"\n")
    (args.staging/"run.json").write_text(json.dumps({"schema":"rv2v-task389-full-run/1","task_id":TASK,"producing_commit":args.producing_commit,"generator_sha256":sha(Path(__file__)),"approved_manifest_sha256":sha(manifest),"requested":args.smoke or 2500,"completed":len(done)},indent=2)+"\n")

if __name__ == "__main__": main()
