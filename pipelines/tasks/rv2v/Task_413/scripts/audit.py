#!/usr/bin/env python3
"""Independent RGB audit: never imports production decode/render/generate."""
import argparse, hashlib, json, subprocess, sys, tempfile
from pathlib import Path
import h5py, imageio_ffmpeg, numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[2]
sys.path[:0]=[str(ROOT),str(REPO)]
from reference.metadata_contract.core.base import validate_sample_directory
from src.pipeline.config import FRAME_COUNT, FPS, PROMPT, REFERENCE_PATH, SOURCE_REVISION
from src.pipeline.identity import canonical_digest, sha256_file, hdf5_member_sha256, write_json_create_only

def decode(path,width,height):
    command=[imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-i",str(path),
             "-f","rawvideo","-pix_fmt","rgb24","-vsync","0","pipe:1"]
    raw=subprocess.check_output(command)
    stride=width*height*3
    if len(raw)%stride: raise ValueError("raw geometry mismatch")
    return np.frombuffer(raw,dtype=np.uint8).reshape(-1,height,width,3)

def audit(snapshot,output,selection,commit,census):
    if census["status"]!="PASS" or census["episode_count"]!=4000: raise ValueError("census")
    if canonical_digest({k:v for k,v in census.items() if k!="census_digest"})!=census["census_digest"]:
        raise ValueError("census digest")
    if selection["census_digest"]!=census["census_digest"]: raise ValueError("selection census")
    actual={p.name for p in output.iterdir() if p.is_dir() and not p.name.startswith(".")}
    if actual!={s["sample_id"] for s in selection["samples"]}: raise ValueError("sample set")
    reports=[]
    episodes={e['episode_key']:e for e in census['episodes']}
    for s in selection["samples"]:
        d=output/s["sample_id"]
        m=validate_sample_directory(d,expected_commit=commit)
        if not isinstance(m,dict) or "optional" not in m:
            m=json.loads((d/"metadata.json").read_text())
        if (d/"prompt.txt").read_text()!=PROMPT+"\n": raise ValueError("prompt")
        indices=list(range(s["start_frame"],s["start_frame"]+81))
        if indices!=s["frame_indices"] or indices!=m["optional"]["frame_indices"]: raise ValueError("indices")
        if m["optional"]["publisher_revision"]!=SOURCE_REVISION: raise ValueError("revision")
        if m['optional']['publisher_pairing_basis']!=episodes[s['episode_key']]['pairing_basis']: raise ValueError('pairing provenance')
        with h5py.File(snapshot/s["hdf5_path"],"r") as f:
            if hdf5_member_sha256(f[s["hdf5_member"]])!=s["hdf5_member_sha256"]: raise ValueError("member")
            if len(f[s["hdf5_member"]+"/actions"])!=s["stream_lengths"]["hdf5"]: raise ValueError("hdf length")
        errors={}
        outputs={}
        for role,key in (("input","agent"),("target","eye")):
            source=snapshot/s[key+"_video_path"]
            if sha256_file(source)!=s[key+"_video_sha256"]: raise ValueError("source bytes")
            source_geometry=episodes[s['episode_key']]['streams']['agentview_rgb' if key=='agent' else 'eye_in_hand_rgb']
            width,height=source_geometry['width'],source_geometry['height']
            if (m['media'][role]['width'],m['media'][role]['height'])!=(width,height): raise ValueError('native geometry metadata mismatch')
            full=decode(source,width,height)
            if len(full)!=s["stream_lengths"]["agentview_rgb" if key=="agent" else "eye_in_hand_rgb"]:
                raise ValueError("source decode length")
            original=full[indices]
            expected_hashes=[hashlib.sha256(f.tobytes()).hexdigest() for f in original]
            if expected_hashes!=m["optional"]["route_identity"][role+"_source_frame_sha256"]: raise ValueError("frame hash route")
            del full
            rendered=decode(d/(role+"_video.mp4"),width,height)
            if len(rendered)!=81: raise ValueError("encoded frame count")
            frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(d/(role+"_video.mp4")))
            if int(frames)!=81 or abs(float(seconds)-4.05)>0.001: raise ValueError("encoded timing")
            # Bound peak memory for native 1024px Input on the approved small worker.
            metrics=[]
            for actual_frame,source_frame in zip(rendered,original):
                diff=actual_frame.astype(np.float32)-source_frame.astype(np.float32)
                metrics.append((np.mean(np.abs(diff)),np.sqrt(np.mean(diff**2))))
            mae,rmse=np.asarray(metrics).T
            if mae.max()>8.0 or rmse.max()>15.0: raise ValueError("source/output pixel route mismatch")
            # Independently encode the correctly indexed original pixels. Exact
            # byte identity also detects subtle off-by-one/repetition that a
            # numerical lossy-codec tolerance alone could accidentally accept.
            with tempfile.TemporaryDirectory(prefix="task413-independent-") as tmp:
                expected=Path(tmp)/"expected.mp4"
                command=[imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error",
                    "-f","rawvideo","-pix_fmt","rgb24","-s:v",f"{width}x{height}","-r","20.00000000",
                    "-i","pipe:0","-an","-c:v","libx264","-profile:v","high","-pix_fmt","yuv420p",
                    "-crf","18","-preset","medium","-movflags","+faststart","-frames:v","81",str(expected)]
                subprocess.run(command,input=original.tobytes(),check=True)
                if sha256_file(expected)!=sha256_file(d/(role+"_video.mp4")):
                    raise ValueError("independent exact encoded frame route differs")
            errors[role]={"max_frame_mae":float(mae.max()),"max_frame_rmse":float(rmse.max())}
            outputs[role]=rendered
        ref=np.array(Image.open(d/REFERENCE_PATH).convert("RGB"))
        if not np.array_equal(ref,outputs["target"][0]): raise ValueError("Reference pixel mismatch")
        if np.array_equal(outputs["input"],outputs["target"]): raise ValueError("Target duplicates Input")
        if np.array_equal(ref,outputs["input"][0]): raise ValueError("Reference duplicates Input")
        if np.array_equal(outputs["target"],np.broadcast_to(ref,outputs["target"].shape)):
            raise ValueError("frozen Reference repeated as Target")
        if any(sha256_file(d/k)!=v for k,v in m["optional"]["payload_sha256"].items()): raise ValueError("payload SHA")
        if set(p.relative_to(d/"reference").as_posix() for p in (d/"reference").rglob("*") if p.is_file())!={"output_example_first_frame.png"}:
            raise ValueError("unexpected Reference data")
        reports.append({"sample_id":s["sample_id"],"status":"PASS","frame_count":81,
            "frame_indices":indices,"pixel_error":errors,"reference_exact_target_frame_zero":True})
    result={"schema_version":"task413-view-independent-audit/1","status":"PASS",
        "sample_count":len(reports),"samples":reports,"checks":{"full_release_census":{
            "episode_count":census["episode_count"],"census_digest":census["census_digest"]},
            "coverage":{"strata":sorted({v for s in selection["samples"] for v in s["strata"]})}},
        "independence":"direct ffmpeg raw RGB decode; no production media/render/generate imports"}
    result["audit_digest"]=canonical_digest(result)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("snapshot","output","selection","census","report"): p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--commit",required=True)
    a=p.parse_args()
    result=audit(a.snapshot,a.output,json.loads(a.selection.read_text()),a.commit,json.loads(a.census.read_text()))
    write_json_create_only(a.report,result)
    print(json.dumps({"status":result["status"],"sample_count":result["sample_count"],"audit_digest":result["audit_digest"]}))
