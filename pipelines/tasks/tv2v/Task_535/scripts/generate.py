#!/usr/bin/env python3
"""Deterministic STSVD paired-sample builder (local development only)."""
from __future__ import annotations
import argparse, hashlib, json, shutil, subprocess
from pathlib import Path
import cv2

PROMPT = "Remove the visible surgical smoke from this laparoscopic video while preserving the same tissue, instruments, camera motion, framing, colors, textures, frame order, and timing. Do not invent anatomy, instruments, or surgical events."

def facts(path: Path) -> dict:
    c=cv2.VideoCapture(str(path))
    if not c.isOpened(): raise RuntimeError(f"cannot open {path}")
    w,h=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)); fps=float(c.get(cv2.CAP_PROP_FPS)); n=0
    while True:
        ok,_=c.read()
        if not ok: break
        n+=1
    c.release()
    if n != 100 or (w,h)!=(1080,720) or abs(fps-25)>1e-3: raise ValueError(f"unexpected media facts: {path}")
    return {"file":"", "width":w, "height":h, "fps":fps, "num_frames":n}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset-root',type=Path,required=True); ap.add_argument('--output-root',type=Path,required=True); ap.add_argument('--max-sequences',type=int); ap.add_argument('--sequence-ids',type=int,nargs='*'); ap.add_argument('--raw-uri',required=True); a=ap.parse_args()
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ids=sorted(int(p.stem.replace('with_smoke','')) for p in (a.dataset_root/'img_dir').glob('with_smoke*.mp4'))
    if a.sequence_ids: ids=sorted(set(a.sequence_ids))
    elif a.max_sequences: ids=ids[:a.max_sequences]
    for i in ids:
        smoke=a.dataset_root/'img_dir'/f'with_smoke{i}.mp4'; clean=a.dataset_root/'clean_dir'/f'without_smoke{i}.mp4'; sid=f'Task_535_laparoscopic_surgical_smoke_removal_{i:09d}'; out=a.output_root/sid
        if out.exists(): raise FileExistsError(f'no-overwrite collision: {out}')
        sf,cf=facts(smoke),facts(clean); sf['file']='input_video.mp4'; cf['file']='target_video.mp4'
        source={"dataset":"STSVD","split":"unspecified","sample_id":str(i),"uri":f"{a.raw_uri.rstrip('/')}/with_smoke{i}.mp4"}
        optional={"source_sequence":str(i),"target_origin":"source_ground_truth"}
        logical={"task":{"id":"Task_535","name":"laparoscopic_surgical_smoke_removal","modality":"v2v"},"source":source,"optional":optional}
        fp=hashlib.sha256(json.dumps(logical,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        out.mkdir(parents=True); shutil.copyfile(smoke,out/'input_video.mp4'); shutil.copyfile(clean,out/'target_video.mp4'); (out/'prompt.txt').write_text(PROMPT+'\n')
        metadata={"schema_version":"1.2","sample_id":sid,"task":logical['task'],"source":source,"media":{"input":sf,"target":cf},"pipeline":{"name":"laparoscopic_surgical_smoke_removal","version":"0.1.0","commit":commit},"optional":optional,"identity":{"sample_fingerprint":fp}}
        (out/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    print(f'generated {len(ids)} samples at {a.output_root}')
if __name__=='__main__': main()
