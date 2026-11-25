"""Deterministic annotation raster, video encoding, and independent output measurements."""
import hashlib,json,math,subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np
from . import config as C
from .source import active_objects

def decode_video(path):
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-xerror","-threads","1","-i",str(path),
         "-map","0:v:0","-an","-vsync","0","-f","rawvideo","-pix_fmt","bgr24","-"]
    data=subprocess.check_output(cmd,timeout=90)
    n=C.HEIGHT*C.WIDTH*3
    if len(data)!=C.FRAMES*n:raise ValueError("video-dimensions-or-frame-count")
    cap=cv2.VideoCapture(str(path))
    width,height,fps=cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT),cap.get(cv2.CAP_PROP_FPS)
    count=0
    while True:
        ok,_=cap.read()
        if not ok:break
        count+=1
    cap.release()
    if (width,height,fps,count)!=(C.WIDTH,C.HEIGHT,float(C.FPS),C.FRAMES):
        raise ValueError("independent-video-probe")
    return np.frombuffer(data,np.uint8).reshape(C.FRAMES,C.HEIGHT,C.WIDTH,3)

def raster_frame(original,f,annotation,masks):
    out=original.copy()
    support=np.zeros(original.shape[:2],bool)
    active=active_objects(annotation["collision"]).get(f,{})
    palette={oid:C.RGB_COLORS[i][::-1] for i,oid in enumerate(sorted(o["object_id"] for o in annotation["object_property"]))}
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*C.OUTLINE_RADIUS+1,)*2)
    for oid,(weight,is_event) in sorted(active.items()):
        mask=masks[f,oid]
        band=cv2.dilate(mask.astype(np.uint8),k).astype(bool)&~mask
        color=np.asarray(palette[oid],np.float32)
        if is_event:
            out[mask]=np.rint(out[mask].astype(np.float32)*(1-C.EVENT_FILL_ALPHA)+color*C.EVENT_FILL_ALPHA).astype(np.uint8)
            support|=mask
        out[band]=np.rint(out[band].astype(np.float32)*(1-weight)+color*weight).astype(np.uint8)
        support|=band
    if not np.array_equal(out[~support],original[~support]):raise ValueError("raster-exterior-changed")
    return out,support

def encode_video(path,frames):
    exe=imageio_ffmpeg.get_ffmpeg_exe()
    cmd=[exe,"-v","error","-nostdin","-n","-f","rawvideo","-pix_fmt","yuv420p","-s",f"{C.WIDTH}x{C.HEIGHT}",
         "-r",str(C.FPS),"-i","-","-an","-map_metadata","-1",
         "-c:v","libx264","-preset","medium","-crf",str(C.CRF),"-threads","1",
         "-colorspace","smpte170m","-color_primaries","smpte170m","-color_trc","smpte170m",
         "-movflags","+faststart",str(path)]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for frame in frames:process.stdin.write(frame.tobytes())
        process.stdin.close()
        error=process.stderr.read()
        if process.wait(timeout=90):raise RuntimeError(error.decode(errors="replace"))
    except BaseException:
        process.kill();process.wait();raise

def audit_output(source,target,annotation,masks):
    original=decode_video(source);decoded=decode_video(target)
    hist=np.zeros(256,np.int64);squared=0;count=0;raster_changes=[];event_frames=[];overlay_ratios=[];object_ratios=[]
    for f in range(C.FRAMES):
        expected,support=raster_frame(original[f],f,annotation,masks)
        changed=np.any(expected!=original[f],axis=2)
        if np.any(changed&~support):raise ValueError("outside-raster-change")
        if changed.any():
            raster_changes.append(f)
            intended=(decoded[f].astype(np.float32)-expected.astype(np.float32))**2
            absent=(original[f].astype(np.float32)-expected.astype(np.float32))**2
            ratio=float(intended[support].sum()/max(float(absent[support].sum()),1))
            overlay_ratios.append(ratio)
            if ratio>0.5:raise ValueError(f"overlay-missing-or-incorrect:{f}:{ratio}")
            kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*C.OUTLINE_RADIUS+1,)*2)
            for oid,(_,is_event) in active_objects(annotation["collision"])[f].items():
                mask=masks[f,oid]
                component=cv2.dilate(mask.astype(np.uint8),kernel).astype(bool)
                if not is_event:component &= ~mask
                baseline=float(absent[component].sum())
                if baseline>0:
                    object_ratio=float(intended[component].sum()/baseline)
                    object_ratios.append(object_ratio)
                    if object_ratio>0.8:raise ValueError(f"participant-overlay-missing:{f}:{oid}:{object_ratio}")
        errors=np.abs(decoded[f].astype(np.int16)-original[f].astype(np.int16))[~support]
        hist+=np.bincount(errors.ravel(),minlength=256)
        squared+=int(np.square(errors.astype(np.int32)).sum());count+=errors.size
    expected_frames=sorted(active_objects(annotation["collision"]))
    if annotation["collision"] and raster_changes!=expected_frames:raise ValueError("wrong-active-frame-set")
    psnr=99.0 if squared==0 else 10*math.log10(255**2/(squared/count))
    p99=int(np.searchsorted(hist.cumsum(),math.ceil(count*.99)))
    if psnr<40 or p99>8:raise ValueError(f"exterior-compression-error:{psnr}:{p99}")
    return {"complete_decode_frames":C.FRAMES,"fps":C.FPS,"duration_seconds":C.FRAMES/C.FPS,
            "exact_preencode_exterior":True,"postencode_exterior_psnr_db":psnr,
            "postencode_exterior_p99_channel_error":p99,"raster_active_frames":raster_changes,
            "exact_collision_frames":[e["frame_id"] for e in annotation["collision"]],
            "worst_overlay_error_ratio":max(overlay_ratios,default=0),
            "worst_participant_error_ratio":max(object_ratios,default=0),"browser_visual_review":False}

def code_digest(task_root):
    names=sorted(p for p in Path(task_root).rglob("*") if p.is_file() and
        (p.suffix==".py" or p.name in {"requirements.txt","prompt.txt"}) and "archive" not in p.parts and "__pycache__" not in p.parts)
    records={str(p.relative_to(task_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in names}
    return hashlib.sha256(json.dumps(records,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def decode_yuv_video(path):
    data=subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-xerror","-threads","1",
        "-i",str(path),"-map","0:v:0","-an","-vsync","0","-f","rawvideo","-pix_fmt","yuv420p","-"],timeout=90)
    n=C.HEIGHT*C.WIDTH*3//2
    if len(data)!=C.FRAMES*n:raise ValueError("native-yuv-frame-count")
    return np.frombuffer(data,np.uint8).reshape(C.FRAMES,C.HEIGHT*3//2,C.WIDTH)

def composite_native_yuv(native, rendered, support):
    """Keep native source planes outside the exact luma/2x2 chroma support."""
    out=native.copy();converted=cv2.cvtColor(rendered,cv2.COLOR_BGR2YUV_I420)
    size=C.HEIGHT*C.WIDTH
    dst=out.ravel();src=converted.ravel()
    ymask=support.ravel()
    cmask=support.reshape(C.HEIGHT//2,2,C.WIDTH//2,2).any(axis=(1,3)).ravel()
    dst[:size][ymask]=src[:size][ymask]
    dst[size:size+size//4][cmask]=src[size:size+size//4][cmask]
    dst[size+size//4:][cmask]=src[size+size//4:][cmask]
    return out
