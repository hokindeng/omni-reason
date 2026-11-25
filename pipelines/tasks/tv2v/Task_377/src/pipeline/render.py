"""Dependency-light deterministic frame-aligned Task 377 rendering."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .config import (FPS, INPUT_HEIGHT, INPUT_WIDTH, TARGET_HEIGHT, TARGET_WIDTH,
                     TRACE_MIN_RAD, TRACE_MAX_RAD, NEAR_STATIC_RANGE_RAD)

_GLYPHS = {
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    " ": ("00000",) * 7,
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
}


def _text(canvas: np.ndarray, value: str, x: int, y: int, color: tuple[int, int, int], scale: int = 2) -> None:
    cursor = x
    for character in value.upper():
        glyph = _GLYPHS.get(character)
        if glyph is None:
            raise ValueError(f"unsupported footer character: {character!r}")
        for row, bits in enumerate(glyph):
            for column, bit in enumerate(bits):
                if bit == "1":
                    canvas[y + row * scale : y + (row + 1) * scale, cursor + column * scale : cursor + (column + 1) * scale] = color
        cursor += 6 * scale


def _line(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    count = max(abs(x1 - x0), abs(y1 - y0)) + 1
    xs = np.rint(np.linspace(x0, x1, count)).astype(int)
    ys = np.rint(np.linspace(y0, y1, count)).astype(int)
    canvas[ys, xs] = color


def trace_geometry(values: np.ndarray, current: int, left: int, right: int, top: int, bottom: int):
    """Fixed radian scale; one min/max envelope per time pixel, never autoscaled."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("trace must contain finite angles")
    if not 0 <= current < len(values):
        raise ValueError("current frame is outside the episode")
    if values.min() < TRACE_MIN_RAD or values.max() > TRACE_MAX_RAD:
        raise ValueError("angle outside fixed display scale; recalibration and new Gate B required")
    frame_x = np.rint(np.linspace(left, right, len(values))).astype(int)
    xs, starts = np.unique(frame_x, return_index=True)
    lows = np.minimum.reduceat(values, starts)
    highs = np.maximum.reduceat(values, starts)
    def y(v):
        return np.rint(bottom - (v - TRACE_MIN_RAD) / (TRACE_MAX_RAD - TRACE_MIN_RAD) * (bottom - top)).astype(int)
    return xs, y(highs), y(lows), y((lows + highs) / 2), int(frame_x[current])


def render_frame(frame: np.ndarray, angles: np.ndarray, current: int) -> np.ndarray:
    if frame.shape != (INPUT_HEIGHT, INPUT_WIDTH, 3):
        raise ValueError(f"unexpected input frame shape: {frame.shape}")
    values = np.asarray(angles, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("angles must be finite Nx2 values")
    if not 0 <= current < len(values):
        raise ValueError("current frame is outside the episode")
    canvas = np.full((TARGET_HEIGHT, TARGET_WIDTH, 3), 20, dtype=np.uint8)
    canvas[:INPUT_HEIGHT] = frame
    labels = ("RIGHT", "LEFT")
    colors = ((255, 190, 82), (126, 220, 126))
    for channel in range(2):
        x0 = 16 + channel * 312
        x1 = x0 + 296
        y0 = INPUT_HEIGHT + 8
        color = colors[channel]
        _text(canvas, f"{labels[channel]} {values[current, channel]:+.6f} RAD", x0, y0, color, 2)
        low = float(values[:, channel].min())
        high = float(values[:, channel].max())
        _text(canvas, f"AXIS {TRACE_MIN_RAD:+.3f} {TRACE_MAX_RAD:+.3f} RAD", x0, y0 + 20, (205, 205, 205), 1)
        if high - low <= NEAR_STATIC_RANGE_RAD:
            _text(canvas, "NEAR STATIC", x0 + 204, y0 + 20, (205, 205, 205), 1)
        chart_top, chart_bottom = y0 + 32, y0 + 79
        canvas[chart_top, x0 : x1 + 1] = 90
        canvas[chart_bottom, x0 : x1 + 1] = 90
        canvas[chart_top : chart_bottom + 1, x0] = 90
        canvas[chart_top : chart_bottom + 1, x1] = 90
        xs, y_low, y_high, y_mid, marker_x = trace_geometry(
            values[:, channel], current, x0 + 1, x1 - 1, chart_top + 1, chart_bottom - 1
        )
        for index, x in enumerate(xs):
            # Min/max envelopes retain brief extrema when many frames share one pixel.
            _line(canvas, int(x), int(y_low[index]), int(x), int(y_high[index]), color)
            if index:
                _line(canvas, int(xs[index - 1]), int(y_mid[index - 1]), int(x), int(y_mid[index]), color)
        _line(canvas, marker_x, chart_top, marker_x, chart_bottom, (245, 245, 245))
    return canvas


def decode(path: Path) -> list[np.ndarray]:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    result = subprocess.run(command, check=True, capture_output=True)
    frame_bytes = INPUT_WIDTH * INPUT_HEIGHT * 3
    if len(result.stdout) == 0 or len(result.stdout) % frame_bytes:
        raise ValueError("input episode raw decode is empty or incomplete")
    array = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, INPUT_HEIGHT, INPUT_WIDTH, 3)
    return [frame.copy() for frame in array]


def encode(frames: list[np.ndarray], output: Path, fps: float = FPS) -> None:
    if not frames:
        raise ValueError("cannot encode an empty frame list")
    if any(frame.shape != (TARGET_HEIGHT, TARGET_WIDTH, 3) for frame in frames):
        raise ValueError("target frame geometry drift")
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{TARGET_WIDTH}x{TARGET_HEIGHT}",
        "-r", f"{fps:g}", "-i", "pipe:0", "-frames:v", str(len(frames)),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-threads", "1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
        "-map_metadata", "-1", "-movflags", "+faststart", str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise subprocess.CalledProcessError(process.returncode, command)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"video encoder produced no bytes: {output}")


class PreparedRenderer:
 def __init__(self,angles):
  values=np.asarray(angles,dtype=np.float64)
  if values.ndim!=2 or values.shape[1]!=2 or not len(values) or not np.isfinite(values).all():raise ValueError('angles must be finite nonempty Nx2')
  self.values=values.copy();self.values.flags.writeable=False
  self.base=np.full((TARGET_HEIGHT,TARGET_WIDTH,3),20,dtype=np.uint8)
  self.markers=[];self.colors=((255,190,82),(126,220,126))
  for channel in range(2):
   x0=16+channel*312;x1=x0+296;y0=INPUT_HEIGHT+8
   low=float(values[:,channel].min());high=float(values[:,channel].max())
   _text(self.base,f'AXIS {TRACE_MIN_RAD:+.3f} {TRACE_MAX_RAD:+.3f} RAD',x0,y0+20,(205,205,205),1)
   if high-low<=NEAR_STATIC_RANGE_RAD:_text(self.base,'NEAR STATIC',x0+204,y0+20,(205,205,205),1)
   top,bottom=y0+32,y0+79
   self.base[top,x0:x1+1]=90;self.base[bottom,x0:x1+1]=90;self.base[top:bottom+1,x0]=90;self.base[top:bottom+1,x1]=90
   xs,yl,yh,ym,_=trace_geometry(values[:,channel],0,x0+1,x1-1,top+1,bottom-1)
   for k,x in enumerate(xs):
    _line(self.base,int(x),int(yl[k]),int(x),int(yh[k]),self.colors[channel])
    if k:_line(self.base,int(xs[k-1]),int(ym[k-1]),int(x),int(ym[k]),self.colors[channel])
   self.markers.append(np.rint(np.linspace(x0+1,x1-1,len(values))).astype(int))
 def frame(self,frame,current):
  if frame.shape!=(INPUT_HEIGHT,INPUT_WIDTH,3):raise ValueError('input geometry')
  if not 0<=current<len(self.values):raise ValueError('current index')
  out=self.base.copy();out[:INPUT_HEIGHT]=frame
  for channel,label in enumerate(('RIGHT','LEFT')):
   _text(out,f'{label} {self.values[current,channel]:+.6f} RAD',16+channel*312,INPUT_HEIGHT+8,self.colors[channel],2)
   _line(out,int(self.markers[channel][current]),INPUT_HEIGHT+40,int(self.markers[channel][current]),INPUT_HEIGHT+87,(245,245,245))
  return out
def stream_render(source: Path, target: Path, angles: np.ndarray) -> None:
 if target.exists():raise FileExistsError(target)
 renderer=PreparedRenderer(angles);n=len(angles)
 dc=['ffmpeg','-hide_banner','-loglevel','error','-i',str(source),'-f','rawvideo','-pix_fmt','rgb24','pipe:1']
 ec=['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s:v',f'{TARGET_WIDTH}x{TARGET_HEIGHT}','-r',f'{FPS:g}','-i','pipe:0','-frames:v',str(n),'-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-threads','1','-fflags','+bitexact','-flags:v','+bitexact','-map_metadata','-1','-movflags','+faststart',str(target)]
 dec=subprocess.Popen(dc,stdout=subprocess.PIPE)
 try:enc=subprocess.Popen(ec,stdin=subprocess.PIPE)
 except BaseException:
  dec.terminate();dec.wait();raise
 size=INPUT_HEIGHT*INPUT_WIDTH*3;count=0
 try:
  while True:
   b=dec.stdout.read(size)
   if not b:break
   if len(b)!=size or count>=n:raise ValueError('source frame count mismatch')
   f=np.frombuffer(b,np.uint8).reshape(INPUT_HEIGHT,INPUT_WIDTH,3)
   enc.stdin.write(renderer.frame(f,count).tobytes());count+=1
  dec.stdout.close();enc.stdin.close()
  if dec.wait() or enc.wait() or count!=n:raise ValueError('codec failure or frame count mismatch')
 except BaseException:
  for p in [dec,enc]:
   if p.poll() is None:p.terminate()
  for p in [dec,enc]:p.wait()
  raise
