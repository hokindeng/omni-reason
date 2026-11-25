"""Fitness-AQA temporal error annotation, preserving every decoded source frame."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, tempfile, zipfile
from fractions import Fraction
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from core.base import compute_sample_fingerprint, validate_metadata, resolve_clean_commit

TASK="Task_487"
NAME="workout_form_error_annotation"
W,H,SCENE_H=640,608,480
RAW="s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_487_workout_form_error_annotation_data-pipeline/fitness-aqa-release-20260921/"
LABELS={"OHP": {"error_elbows":"Elbow error","error_knees":"Knee error"},
        "Squat":{"error_knees_forward":"Knees forward","error_knees_inward":"Knees inward"}}
PROMPT=("Preserve the exercise footage, frame order, and timing. In the reserved black footer, "
        "name the exercise and show the current status of each assessed form-error category: "
        "elbow and knee errors for overhead press, or knees-forward and knees-inward errors for squat. "
        "Show ERROR in red only while the corresponding form error occurs; otherwise show No annotated error. "
        "Do not correct the movement, draw body masks or skeletons, or assess other error types.\n")
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024**2),b""):h.update(b)
    return h.hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def active(intervals,t):return any(Fraction(str(a)) <= t < Fraction(str(b)) for a,b in intervals)
def footer(exercise,labels,frame,fps):
    im=Image.new("RGB",(W,H-SCENE_H),(0,0,0));d=ImageDraw.Draw(im)
    title="Overhead press" if exercise=="OHP" else "Squat"
    d.text((16,10),title,fill=(255,255,255),font=ImageFont.load_default(size=24))
    t=Fraction(frame,1)/Fraction(fps)
    for i,(key,title) in enumerate(LABELS[exercise].items()):
        error=active(labels[key],t)
        d.text((16,48+34*i),title+": "+("ERROR" if error else "No annotated error"),
               fill=(255,0,0) if error else (220,220,220),font=ImageFont.load_default(size=21))
    return im.tobytes()
def eligibility(r):
    if "error" in r:return "source_decode_failure"
    if r["frames"]<2:return "fewer_than_two_frames"
    if not .1 <= r["fps"] <= 120:return "invalid_fps"
    if abs(r["frames"]/r["fps"]-r["duration"])>1/r["fps"]+.001:return "inconsistent_timing"
    if r["annotation_excess"]>1/r["fps"]+.001:return "annotation_out_of_bounds"
    if Fraction(r["fps_rational"]) != Fraction(r["r_frame_rate"]):return "variable_or_ambiguous_frame_rate"
    return None
def candidates(census):
    rows=sorted(census,key=lambda r:(r["exercise"],r["key"]))
    good=[];excluded=[]
    seen=set()
    label_sets={}
    for r in rows:
        if "sha256" in r:label_sets.setdefault(r["sha256"],set()).add(canonical(r["labels"]))
    for r in rows:
        reason=eligibility(r)
        if not reason and len(label_sets[r["sha256"]])>1:reason="contradictory_duplicate_labels"
        if not reason and r["sha256"] in seen:reason="exact_source_duplicate"
        if reason:excluded.append({"exercise":r["exercise"],"key":r["key"],"reason":reason});continue
        seen.add(r["sha256"])
        q=dict(r);q["ordinal"]=len(good);q["sample_id"]=f"{TASK}_{NAME}_{len(good):09d}"
        good.append(q)
    return good,excluded
def probe(path,ffprobe):
    result=subprocess.run([ffprobe,"-v","error","-count_frames","-show_streams","-of","json",str(path)],capture_output=True,check=True)
    if result.stderr.strip():raise ValueError("decode errors: "+result.stderr.decode()[:200])
    streams=json.loads(result.stdout)["streams"]
    if len(streams)!=1 or streams[0]["codec_type"]!="video":raise ValueError("expected one video stream")
    v=streams[0]
    return dict(file=Path(path).name,width=v["width"],height=v["height"],fps=float(Fraction(v["avg_frame_rate"])),num_frames=int(v["nb_read_frames"]))
def make_metadata(r,commit):
    media={role:dict(file=role+"_video.mp4",width=W,height=H,fps=r["fps"],num_frames=r["frames"]) for role in ["input","target"]}
    m=dict(schema_version="1.2",sample_id=r["sample_id"],task=dict(id=TASK,name=NAME,modality="v2v"),
       source=dict(dataset="Fitness-AQA",split=r["official_split"],sample_id=r["exercise"]+"/"+r["key"],uri=RAW+r["exercise"]+"/Labeled_Dataset/videos.zip"),
       media=media,pipeline=dict(name=NAME,version="0.1.0",commit=commit),
       optional=dict(exercise=r["exercise"],archive_member="videos/"+r["key"]+".mp4",source_sha256=r["sha256"],source_group_id=r["group_id"],
          source_width=r["width"],source_height=r["height"],source_frame_rate=r["fps_rational"],error_intervals_seconds=r["labels"],
          source_duration_seconds=r["duration"],annotation_end_excess_seconds=r["annotation_excess"]),identity={})
    m["identity"]["sample_fingerprint"]=compute_sample_fingerprint(m);validate_metadata(m,require_1_2=True,expected_commit=commit)
    return m
def scene_md5(path,ffmpeg):
    r=subprocess.run([ffmpeg,"-v","error","-threads","1","-i",str(path),"-vf",f"crop={W}:{SCENE_H}:0:0","-f","framemd5","-"],capture_output=True,check=True)
    if r.stderr.strip():raise ValueError("scene decode failed")
    return [x.split(",")[-1].strip() for x in r.stdout.decode().splitlines() if x and not x.startswith("#")]
def verify_sample(dest,receipt,expected,ffprobe,ffmpeg):
    names={"input_video.mp4","target_video.mp4","prompt.txt","metadata.json"}
    if {p.name for p in dest.iterdir()}!=names:raise ValueError("four-file mismatch")
    if json.loads((dest/"metadata.json").read_text())!=expected:raise ValueError("metadata identity collision")
    if (dest/"prompt.txt").read_text()!=PROMPT:raise ValueError("prompt mismatch")
    if {p.name:sha(p) for p in dest.iterdir()}!=receipt["sha256"]:raise ValueError("existing payload drift")
    for role in ["input","target"]:
        if probe(dest/(role+"_video.mp4"),ffprobe)!=expected["media"][role]:raise ValueError("media mismatch")
    if scene_md5(dest/"input_video.mp4",ffmpeg)!=scene_md5(dest/"target_video.mp4",ffmpeg):raise ValueError("footage changed outside footer")
def generate(r,archive_root,output,receipts,commit,ffmpeg,ffprobe):
    dest=output/r["sample_id"];rp=receipts/(r["sample_id"]+".json");expected=make_metadata(r,commit)
    if dest.exists():
        if not rp.exists():raise ValueError("unrecognized existing output "+str(dest))
        verify_sample(dest,json.loads(rp.read_text()),expected,ffprobe,ffmpeg)
        return dict(sample_id=r["sample_id"],result="verified-no-op")
    if rp.exists():raise ValueError("receipt exists without output")
    output.mkdir(parents=True,exist_ok=True);receipts.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="task487-",dir=output.parent) as tmp:
        tmp=Path(tmp);raw=tmp/"source.mp4";package=tmp/"package";package.mkdir()
        with zipfile.ZipFile(archive_root/(r["exercise"]+".zip")) as z:raw.write_bytes(z.read("videos/"+r["key"]+".mp4"))
        if sha(raw)!=r["sha256"]:raise ValueError("Raw member changed")
        ts=json.loads(subprocess.check_output([ffprobe,"-v","error","-select_streams","v:0","-show_frames","-show_entries","frame=best_effort_timestamp_time","-of","json",str(raw)]))["frames"]
        if len(ts)!=r["frames"] or any(abs(float(t["best_effort_timestamp_time"])-i/r["fps"])>0.0001 for i,t in enumerate(ts)):
            raise ValueError("source timestamps are not zero-origin uniform native frames")
        filt=f"scale={W}:{SCENE_H}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={W}:{SCENE_H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
        log=(tmp/"ffmpeg.log").open("wb")
        dec=subprocess.Popen([ffmpeg,"-v","error","-threads","1","-i",str(raw),"-an","-vf",filt,"-vsync","0","-pix_fmt","rgb24","-f","rawvideo","-"],stdout=subprocess.PIPE,stderr=log)
        enc=[]
        for role in ["input","target"]:
            enc.append(subprocess.Popen([ffmpeg,"-v","error","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",r["fps_rational"],
                "-i","-","-an","-c:v","libx264","-preset","fast","-crf","0","-pix_fmt","yuv420p","-threads","1","-map_metadata","-1",
                "-fflags","+bitexact","-flags:v","+bitexact","-movflags","+faststart","-n",str(package/(role+"_video.mp4"))],stdin=subprocess.PIPE,stderr=log))
        n=0;blank=bytes(W*(H-SCENE_H)*3);size=W*SCENE_H*3
        try:
            while True:
                b=dec.stdout.read(size)
                if not b:break
                if len(b)!=size:raise ValueError("partial decoded frame")
                enc[0].stdin.write(b+blank);enc[1].stdin.write(b+footer(r["exercise"],r["labels"],n,r["fps_rational"]));n+=1
        finally:
            dec.stdout.close()
            for p in enc:p.stdin.close()
        if dec.wait()!=0 or any(p.wait()!=0 for p in enc):raise ValueError("ffmpeg error")
        log.close()
        if n!=r["frames"]:raise ValueError("source frame-count drift")
        if (tmp/"ffmpeg.log").stat().st_size:raise ValueError("ffmpeg emitted errors")
        (package/"prompt.txt").write_text(PROMPT)
        (package/"metadata.json").write_text(json.dumps(expected,indent=2,ensure_ascii=False)+"\n")
        receipt=dict(sample_id=r["sample_id"],sha256={p.name:sha(p) for p in package.iterdir()},bytes={p.name:p.stat().st_size for p in package.iterdir()})
        verify_sample(package,receipt,expected,ffprobe,ffmpeg)
        # Atomic directory publication. An interrupted rename without a receipt fails closed.
        package.rename(dest)
        with rp.open("x") as f:json.dump(receipt,f,indent=2)
    return dict(sample_id=r["sample_id"],result="created")
def main():
    ap=argparse.ArgumentParser()
    for name in ["census","archive-root","metadata-root","output","receipts","ffmpeg","ffprobe"]:ap.add_argument("--"+name,required=True)
    ap.add_argument("--max-samples",type=int,default=2);ap.add_argument("--indices");ap.add_argument("--repository",required=True)
    a=ap.parse_args();
    if a.max_samples<1:ap.error("--max-samples must be positive")
    root=Path(__file__).resolve().parents[2];lock=json.loads((root/"sources.lock.json").read_text())
    if sha(a.census)!=lock["census_sha256"]:raise ValueError("census digest changed")
    for ex,expected in lock["archives"].items():
        if sha(Path(a.archive_root)/(ex+".zip"))!=expected["sha256"]:raise ValueError("archive digest mismatch")
    for rel,expected in lock["label_files"].items():
        if sha(Path(a.metadata_root)/rel)!=expected:raise ValueError("label digest mismatch")
    rows,excluded=candidates(json.loads(Path(a.census).read_text()))
    if len(rows)!=lock["eligible_count"]:raise ValueError("population count drift")
    if a.indices:
        indices=json.loads(Path(a.indices).read_text())
        if len(indices)!=len(set(indices)) or any(not isinstance(i,int) or not 0<=i<len(rows) for i in indices):raise ValueError("invalid selection")
    else:indices=list(range(min(a.max_samples,len(rows))))
    commit=resolve_clean_commit(a.repository)
    results=[generate(rows[i],Path(a.archive_root),Path(a.output),Path(a.receipts),commit,a.ffmpeg,a.ffprobe) for i in indices]
    print(json.dumps(dict(commit=commit,eligible=len(rows),excluded=len(excluded),results=results),indent=2))
if __name__=="__main__":main()
