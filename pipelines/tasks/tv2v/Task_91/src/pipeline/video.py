"""FFmpeg probing and frame-exact segment rendering."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Probe:
    width: int
    height: int
    fps: Fraction
    frames: int


def run(command: list[str]) -> str:
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout


def probe(path: Path) -> Probe:
    value = json.loads(run(["ffprobe","-v","error","-count_frames","-select_streams","v:0","-show_entries","stream=width,height,avg_frame_rate,nb_read_frames,nb_frames","-of","json",str(path)]))
    streams = value.get("streams", [])
    if len(streams) != 1:
        raise ValueError("source must contain exactly one video stream")
    stream = streams[0]
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    result = Probe(int(stream["width"]), int(stream["height"]), Fraction(stream["avg_frame_rate"]), int(frames))
    if min(result.width, result.height, result.frames) <= 0 or result.fps <= 0:
        raise ValueError("invalid source media")
    return result


def render(source: Path, output: Path, start: int, end: int, source_probe: Probe) -> Probe:
    if not 0 <= start < end <= source_probe.frames:
        raise ValueError("invalid frame range")
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = f"{source_probe.fps.numerator}/{source_probe.fps.denominator}"
    vf = f"select=between(n\\,{start}\\,{end-1}),setpts=N/({fps}*TB),scale=w='min(640,iw)':h=-2:flags=lanczos,pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black,format=yuv420p"
    run(["ffmpeg","-v","error","-nostdin","-i",str(source),"-map","0:v:0","-an","-vf",vf,"-r",fps,"-fps_mode","cfr","-c:v","libx264","-crf","0","-preset","medium","-pix_fmt","yuv420p","-threads","1","-movflags","+faststart","-y",str(output)])
    result = probe(output)
    if result.frames != end - start:
        raise ValueError(f"rendered frame count mismatch: expected {end-start}, observed {result.frames}")
    if result.width > 640 or result.width % 2 or result.height % 2:
        raise ValueError("rendered geometry mismatch")
    return result


def render_frozen_intervals(source: Path, output: Path, start: int, end: int, intervals: tuple[tuple[int, int], ...], source_probe: Probe) -> Probe:
    """Render a frame-count-preserving Input with previous-frame holds."""
    if not 0 <= start < end <= source_probe.frames:
        raise ValueError("invalid frame range")
    total = end - start
    if not intervals or intervals[0][0] <= 0 or intervals[-1][1] >= total:
        raise ValueError("freeze intervals must be non-empty and interior")
    fps = f"{source_probe.fps.numerator}/{source_probe.fps.denominator}"
    chains: list[str] = []
    labels: list[str] = []
    cursor = 0
    for index, (left, right) in enumerate(intervals):
        if left < cursor or left >= right:
            raise ValueError("freeze intervals must be ordered and disjoint")
        normal_label = f"n{index}"
        freeze_label = f"f{index}"
        chains.append(f"[0:v]trim=start_frame={start+cursor}:end_frame={start+left},setpts=N/({fps}*TB)[{normal_label}]")
        chains.append(f"[0:v]trim=start_frame={start+left-1}:end_frame={start+left},loop=loop={right-left-1}:size=1:start=0,setpts=N/({fps}*TB)[{freeze_label}]")
        labels.extend([f"[{normal_label}]",f"[{freeze_label}]"])
        cursor = right
    chains.append(f"[0:v]trim=start_frame={start+cursor}:end_frame={end},setpts=N/({fps}*TB)[tail]")
    labels.append("[tail]")
    chains.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0,scale=w='min(640,iw)':h=-2:flags=lanczos,pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:black,format=yuv420p,setpts=N/({fps}*TB)[out]")
    output.parent.mkdir(parents=True, exist_ok=True)
    run(["ffmpeg","-v","error","-nostdin","-i",str(source),"-filter_complex",";".join(chains),"-map","[out]","-an","-frames:v",str(total),"-r",fps,"-fps_mode","cfr","-c:v","libx264","-crf","0","-preset","medium","-pix_fmt","yuv420p","-threads","1","-movflags","+faststart","-y",str(output)])
    result = probe(output)
    if result.frames != total or result.fps != source_probe.fps:
        raise ValueError("frozen Input frame count or FPS mismatch")
    return result


def frame_hashes(path: Path, start: int | None = None) -> list[str]:
    command = ["ffmpeg","-v","error","-nostdin","-i",str(path)]
    if start is not None:
        command += ["-vf",f"trim=start_frame={start},setpts=PTS-STARTPTS"]
    command += ["-an","-pix_fmt","rgb24","-f","framemd5","-"]
    return [line.rsplit(",",1)[-1].strip() for line in run(command).splitlines() if line and not line.startswith("#")]


def raw_yuv420_frames(path: Path, info: Probe) -> np.ndarray:
    """Decode frames for tolerant, codec-independent relationship checks."""
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-an", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
    frame_bytes = info.width * info.height * 3 // 2
    values = np.frombuffer(result.stdout, dtype=np.uint8)
    if frame_bytes <= 0 or values.size != info.frames * frame_bytes:
        raise ValueError("decoded raw-frame size mismatch")
    return values.reshape(info.frames, frame_bytes)
