#!/usr/bin/env python3
"""Task_6 palette, target-rendering, image-loading, and video-writing helpers.

Candidate discovery, deterministic IDs, resume, metadata, and publication live in
``pipeline.py``. This module deliberately has no S3 destination or counter state.

v2 (2026-07-13): prompt + metadata now state the exact colour legend. Palettes
come from palettes.json (same directory) — one authoritative table per dataset,
verified against raw label pixels / official class lists. SYNTHIA targets are
rendered deterministically from GT/LABELS class ids rather than GT/COLOR's
per-instance colours.

v1.2.0 (2026-07-16): targets are label-only masks. Only vehicles, people,
cyclists, lane markings, traffic lights/signs, and closely related task classes
retain their dataset palette colours; every other pixel is black.
"""
import json
import hashlib
import os
import subprocess
import numpy as np, cv2

FPS=10
WIDTH=640

MODULE_DIR=os.path.dirname(os.path.abspath(__file__))
PALETTES=json.load(open(os.path.join(MODULE_DIR,"palettes.json")))
TASK_CONTRACT=json.load(open(os.path.join(MODULE_DIR,"task_contract.json")))
CONTRACT_SOURCES=TASK_CONTRACT["sources"]

TASK_CLASSES={key:set(source["retained_classes"]) for key,source in CONTRACT_SOURCES.items()}

ID2CLASS_SYNTHIA_SEQS={int(k):v for k,v in
    CONTRACT_SOURCES["synthia_seqs"]["class_id_to_name"].items()}

TARGET_ENCODING=TASK_CONTRACT["render"]["target_encoding"]
DECODED_SEMANTIC_CONTRACT=TASK_CONTRACT["render"]["decoded_target_semantic_contract"]
_PALETTE_CLASS_LUTS={}

def task_palette_classes(source_key):
    source=CONTRACT_SOURCES[source_key]
    return [c for c in PALETTES[source["palette_key"]]["classes"]
            if c["class"] in TASK_CLASSES[source_key]]

def legend_text(source_key):
    """Return the exact retained-class RGB legend."""
    classes=task_palette_classes(source_key)
    return "; ".join(f'{c["class"]}: rgb({c["rgb"][0]},{c["rgb"][1]},{c["rgb"][2]})' for c in classes)

def build_prompt(source_key):
    pal_key=CONTRACT_SOURCES[source_key]["palette_key"]
    return ("This is a driving video. Produce a label-only semantic segmentation video on a "
            "black canvas. Do not copy or blend any RGB pixels from the input. Keep only "
            "task-relevant classes (vehicles, people, cyclists, lane markings where available, "
            "traffic lights/signs, and related moving objects); render all other pixels black. "
            f"Intended target colour legend ({PALETTES[pal_key]['name']}) — "
            f"{legend_text(source_key)}.")

def palette_meta(source_key):
    pal_key=CONTRACT_SOURCES[source_key]["palette_key"]
    p=PALETTES[pal_key]
    return {"name":p["name"],"source":p["source"],"classes":task_palette_classes(source_key),
            "render":{"mode":"label_only_on_black","background_rgb":[0,0,0],
                      "rgb_overlay":False},
            "target_encoding":TARGET_ENCODING,
            "decoded_target_semantic_contract":DECODED_SEMANTIC_CONTRACT,
            "contract_version":TASK_CONTRACT["schema_version"]}

def declared_rgb(source_key):
    """Return black plus the frozen retained RGB colours, without duplicates."""
    colours=[[0,0,0]]+[entry["rgb"] for entry in task_palette_classes(source_key)]
    return np.array(list(dict.fromkeys(tuple(c) for c in colours)),dtype=np.float32)

def nearest_palette_class_map(frame_bgr,source_key):
    """Map a BGR frame to its nearest frozen source-palette class index."""
    lut=_PALETTE_CLASS_LUTS.get(source_key)
    if lut is None:
        palette_bgr=declared_rgb(source_key)[:,::-1].astype(np.int32)
        lut=np.empty((256,256,256),dtype=np.uint8)
        green,red=np.meshgrid(
            np.arange(256,dtype=np.int32),
            np.arange(256,dtype=np.int32),
            indexing="ij",
        )
        for blue_start in range(0,256,8):
            blue=np.arange(blue_start,blue_start+8,dtype=np.int32)[:,None,None]
            colours=np.stack(
                np.broadcast_arrays(blue,green[None,:,:],red[None,:,:]),axis=-1
            ).reshape(-1,3)
            delta=colours[:,None,:]-palette_bgr[None,:,:]
            lut[blue_start:blue_start+8]=np.argmin(
                np.sum(delta*delta,axis=2),axis=1
            ).reshape(8,256,256)
        _PALETTE_CLASS_LUTS[source_key]=lut
    return lut[frame_bgr[:,:,0],frame_bgr[:,:,1],frame_bgr[:,:,2]]

def target_round_trip_audit(expected_frames,target_path,source_key):
    """Compare decoded palette classes with exact pre-encode target classes."""
    radius=int(DECODED_SEMANTIC_CONTRACT["boundary_radius_pixels"])
    limit=float(DECODED_SEMANTIC_CONTRACT[
        "maximum_interior_mismatch_fraction_per_frame"
    ])
    capture=cv2.VideoCapture(str(target_path))
    total_mismatches=0
    total_interior=0
    boundary_mismatches=0
    maximum_fraction=0.0
    decoded_frames=0
    try:
        for expected in expected_frames:
            ok,decoded=capture.read()
            if not ok:
                raise ValueError("Decoded target ended before the pre-encode target")
            decoded_frames+=1
            pad_bottom=decoded.shape[0]-expected.shape[0]
            pad_right=decoded.shape[1]-expected.shape[1]
            if pad_bottom not in (0,1) or pad_right not in (0,1):
                raise ValueError("Decoded target geometry differs beyond the frozen even padding")
            if pad_bottom or pad_right:
                expected=cv2.copyMakeBorder(
                    expected,0,pad_bottom,0,pad_right,
                    cv2.BORDER_CONSTANT,value=(0,0,0),
                )
            expected_map=nearest_palette_class_map(expected,source_key)
            decoded_map=nearest_palette_class_map(decoded,source_key)
            boundary=np.zeros(expected_map.shape,dtype=np.uint8)
            boundary[:,1:]|=(expected_map[:,1:]!=expected_map[:,:-1])
            boundary[1:,:]|=(expected_map[1:,:]!=expected_map[:-1,:])
            boundary=cv2.dilate(
                boundary,
                np.ones((2*radius+1,2*radius+1),dtype=np.uint8),
            ).astype(bool)
            mismatch=expected_map!=decoded_map
            interior=~boundary
            interior_count=int(interior.sum())
            interior_mismatches=int((mismatch&interior).sum())
            fraction=(interior_mismatches/interior_count if interior_count else 0.0)
            if fraction>limit:
                raise ValueError(
                    "Task_6 decoded target changes too many interior semantic classes"
                )
            total_mismatches+=interior_mismatches
            total_interior+=interior_count
            boundary_mismatches+=int((mismatch&boundary).sum())
            maximum_fraction=max(maximum_fraction,fraction)
        if capture.read()[0]:
            raise ValueError("Decoded target has more frames than the pre-encode target")
    finally:
        capture.release()
    digest=hashlib.sha256()
    with open(target_path,"rb") as target_file:
        for chunk in iter(lambda:target_file.read(1024*1024),b""):
            digest.update(chunk)
    return {
        "contract_version":TASK_CONTRACT["schema_version"],
        "decoded_frames":decoded_frames,
        "interior_pixels":total_interior,
        "interior_class_mismatches":total_mismatches,
        "boundary_class_mismatches":boundary_mismatches,
        "maximum_interior_mismatch_fraction_per_frame":maximum_fraction,
        "target_sha256":digest.hexdigest(),
        "status":"pass",
    }

def label_only_target(label_bgr, source_key):
    """Keep task palette colours exactly; map every other label pixel to black."""
    target=np.zeros_like(label_bgr)
    for c in task_palette_classes(source_key):
        bgr=np.array(c["rgb"][::-1],dtype=np.uint8)
        match=np.all(label_bgr==bgr,axis=2)
        target[match]=bgr
    return target

def synthia_label_only_target(path, shape, id_to_class, source_key):
    raw=cv2.imread(path,cv2.IMREAD_UNCHANGED)
    if raw is None: return None
    ids=raw[:,:,2] if raw.ndim==3 else raw  # class id is stored in the R channel
    ids=cv2.resize(ids.astype(np.uint8),(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST)
    target=np.zeros((shape[0],shape[1],3),dtype=np.uint8)
    class_to_bgr={c["class"]:c["rgb"][::-1] for c in task_palette_classes(source_key)}
    for class_id,class_name in id_to_class.items():
        if class_name in class_to_bgr: target[ids==class_id]=class_to_bgr[class_name]
    return target

def id_label_only_target(path, shape, id_to_class, source_key, channel=2):
    """Render an integer semantic-id mask using the contract-bound output palette."""
    raw=cv2.imread(path,cv2.IMREAD_UNCHANGED)
    if raw is None: return None
    ids=raw[:,:,channel] if raw.ndim==3 else raw
    ids=cv2.resize(ids,(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST)
    target=np.zeros((shape[0],shape[1],3),dtype=np.uint8)
    class_to_bgr={c["class"]:c["rgb"][::-1] for c in task_palette_classes(source_key)}
    for class_id,class_name in id_to_class.items():
        if class_name in class_to_bgr:
            target[ids==int(class_id)]=class_to_bgr[class_name]
    return target

def load(p,w=WIDTH):
    im=cv2.imread(p);
    if im is None: return None
    h,wd=im.shape[:2]; nw=w; nh=int(h*w/wd)
    return cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA)
def load_lab(p,shape):
    im=cv2.imread(p)
    if im is None: return None
    return cv2.resize(im,(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST)
def write_mp4(frames,path,*,crf=None):
    if not frames: return False
    h,wd=frames[0].shape[:2]; wd+=wd%2; h+=h%2
    command=["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24",
        "-s",f"{frames[0].shape[1]}x{frames[0].shape[0]}","-r",str(FPS),"-i","-",
        "-vf",f"pad={wd}:{h}:0:0","-c:v","libx264"]
    if crf is not None:
        command.extend(["-crf",str(crf)])
    command.extend(["-pix_fmt","yuv420p","-movflags","+faststart",path])
    p=subprocess.Popen(command,stdin=subprocess.PIPE)
    for f in frames: p.stdin.write(f.tobytes())
    p.stdin.close(); return p.wait()==0
