from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import (
    CRF, FPS, FRAMES, GAZE_BGR, HEIGHT, INPUT_CODEC, OUTLINE_BGR,
    OUTLINE_WIDTH, PIX_FMT, PRESET, RING_RADIUS, RING_WIDTH, WIDTH,
)


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    frames: int
    duration: float
    codec: str
    pixel_format: str

    def metadata(self, filename: str) -> dict:
        return {
            "file": filename,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.frames,
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path: Path) -> VideoProbe:
    p = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,codec_name,pix_fmt:format=duration",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    d = json.loads(p.stdout); s = d["streams"][0]
    a,b = map(int, s["avg_frame_rate"].split("/")); fps=a/b
    frames=int(s.get("nb_frames") or round(float(d["format"]["duration"])*fps))
    return VideoProbe(int(s["width"]),int(s["height"]),fps,frames,float(d["format"]["duration"]),s["codec_name"],s["pix_fmt"])


def load_gaze(path: Path, start: int, end: int) -> list[tuple[int,int]]:
    wanted=set(range(start,end)); out={}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row=json.loads(line); i=int(row["frame_index"])
            if i in wanted:
                p=row.get("gaze_centre_in_pixels")
                if not (isinstance(p,list) and len(p)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in p)):
                    raise ValueError(f"invalid gaze at frame {i}")
                x,y=map(lambda v:int(round(v)),p)
                if not (0<=x<WIDTH and 0<=y<HEIGHT): raise ValueError(f"out-of-bounds gaze at frame {i}")
                out[i]=(x,y)
    if set(out)!=wanted: raise ValueError("aligned gaze metadata does not cover the complete Input range")
    return [out[i] for i in range(start,end)]


def decode_window(source: str, start_frame: int, count: int) -> list[np.ndarray]:
    start_seconds=start_frame/FPS
    cmd=["ffmpeg","-v","error","-ss",f"{start_seconds:.9f}","-i",source,"-map","0:v:0","-an","-frames:v",str(count),"-f","rawvideo","-pix_fmt","bgr24","-"]
    p=subprocess.run(cmd,check=True,capture_output=True)
    frame_bytes=WIDTH*HEIGHT*3
    if len(p.stdout)!=count*frame_bytes:
        raise ValueError(f"decoded {len(p.stdout)//frame_bytes} frames, expected {count}")
    a=np.frombuffer(p.stdout,dtype=np.uint8).reshape(count,HEIGHT,WIDTH,3)
    return [x.copy() for x in a]


def encode(frames: Iterable[np.ndarray], path: Path) -> None:
    frames=list(frames)
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","bgr24","-s",f"{WIDTH}x{HEIGHT}","-r",str(FPS),"-i","-","-an","-c:v",INPUT_CODEC,"-crf",str(CRF),"-preset",PRESET,"-pix_fmt",PIX_FMT,"-movflags","+faststart",str(path)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    assert p.stdin
    try:
        for frame in frames:
            if frame.shape!=(HEIGHT,WIDTH,3): raise ValueError("source geometry differs from frozen contract")
            p.stdin.write(frame.tobytes())
        p.stdin.close(); err=p.stderr.read() if p.stderr else b""; rc=p.wait()
    except BaseException:
        p.kill(); raise
    if rc: raise RuntimeError(err.decode("utf-8","replace"))


def render_pair(source: str, start: int, gaze: list[tuple[int,int]], input_path: Path, target_path: Path) -> None:
    frames=decode_window(source,start,FRAMES*2)
    marked=[]
    for frame,(x,y) in zip(frames[:FRAMES],gaze,strict=True):
        yy,xx=np.ogrid[:HEIGHT,:WIDTH]
        distance=(xx-x)**2+(yy-y)**2
        outer=(RING_RADIUS-OUTLINE_WIDTH/2)**2 <= distance
        outer &= distance <= (RING_RADIUS+OUTLINE_WIDTH/2)**2
        inner=(RING_RADIUS-RING_WIDTH/2)**2 <= distance
        inner &= distance <= (RING_RADIUS+RING_WIDTH/2)**2
        frame[outer]=OUTLINE_BGR
        frame[inner]=GAZE_BGR
        marked.append(frame)
    encode(marked,input_path); encode(frames[FRAMES:],target_path)


def validate_media(path: Path) -> VideoProbe:
    q=probe(path)
    if (q.width,q.height,q.frames)!=(WIDTH,HEIGHT,FRAMES): raise ValueError(f"bad media geometry/count: {q}")
    if abs(q.fps-FPS)>1e-6: raise ValueError(f"bad media fps: {q.fps}")
    subprocess.run(["ffmpeg","-v","error","-i",str(path),"-f","null","-"],check=True)
    return q
