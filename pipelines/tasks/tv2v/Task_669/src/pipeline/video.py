"""Deterministic thermal-video encoding, side-panel rendering, and pair audit."""
from __future__ import annotations
import hashlib, json, math, re, subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
from PIL import Image, ImageDraw, ImageFont
from .config import DEFAULT_CONFIG, PipelineConfig

PSNR = re.compile(r"average:([0-9.]+|inf)")

@dataclass(frozen=True)
class VideoProbe:
    width: int; height: int; fps: float; num_frames: int; duration_seconds: float
    codec_name: str; pixel_format: str; video_streams: int; audio_streams: int; data_streams: int
    def media_dict(self, file_name: str) -> dict[str, int | float | str]:
        return {"file": file_name, "width": self.width, "height": self.height,
                "fps": self.fps, "num_frames": self.num_frames}

def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size): digest.update(chunk)
    return digest.hexdigest()

def _rate(value: str | None) -> float:
    if not value or value == "0/0": return 0.0
    try: return float(Fraction(value))
    except (ValueError, ZeroDivisionError): return 0.0

def probe_video(path: str | Path) -> VideoProbe:
    result = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams",
        "-show_format", "-of", "json", str(path)], capture_output=True, text=True)
    if result.returncode: raise ValueError(f"ffprobe failed: {result.stderr.strip()}")
    try:
        payload = json.loads(result.stdout); streams = payload["streams"]
        videos = [s for s in streams if s.get("codec_type") == "video"]
        if len(videos) != 1: raise ValueError("media must contain one video stream")
        video = videos[0]; fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
        duration = float(video.get("duration") or payload["format"]["duration"])
        text = video.get("nb_read_frames") or video.get("nb_frames")
        frames = int(text) if text not in (None, "N/A") else round(duration * fps)
        width, height = int(video["width"]), int(video["height"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("ffprobe returned incomplete data") from exc
    if not all(math.isfinite(float(v)) and float(v) > 0 for v in (width, height, fps, frames, duration)):
        raise ValueError("invalid media properties")
    return VideoProbe(width, height, fps, frames, duration, str(video.get("codec_name") or ""),
        str(video.get("pix_fmt") or ""), 1,
        sum(s.get("codec_type") == "audio" for s in streams), sum(s.get("codec_type") == "data" for s in streams))

def _encoder(config: PipelineConfig, crf: int) -> list[str]:
    return ["-c:v", config.video_codec, "-preset", config.encoder_preset, "-crf", str(crf),
        "-pix_fmt", config.video_pixel_format, "-threads", str(config.video_threads),
        "-fflags", "+bitexact", "-flags:v", "+bitexact", "-movflags", "+faststart"]

def _run(command: list[str], destination: Path) -> VideoProbe:
    if destination.exists(): raise FileExistsError(f"refusing to overwrite {destination}")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode or not destination.is_file() or destination.stat().st_size == 0:
        raise ValueError(f"ffmpeg failed: {result.stderr.strip()}")
    return probe_video(destination)

def plan_temporal_window(source: VideoProbe, *,
                         config: PipelineConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    """Choose one deterministic, native-frame-aligned sample window."""
    config.validate(); start = 0; output_frames = source.num_frames
    mode = "complete-source"
    if source.duration_seconds > config.center_crop_threshold_seconds:
        exact_frames = config.center_crop_duration_seconds * source.fps
        output_frames = round(exact_frames)
        if abs(output_frames - exact_frames) > 0.01 or output_frames >= source.num_frames:
            raise ValueError("center window is not representable at the native FPS")
        start = (source.num_frames - output_frames) // 2
        mode = "center-six-seconds"
    end = start + output_frames
    return {"mode": mode, "threshold_seconds": config.center_crop_threshold_seconds,
            "requested_center_duration_seconds": config.center_crop_duration_seconds,
            "source_frame_start_inclusive": start, "source_frame_end_exclusive": end,
            "output_num_frames": output_frames,
            "source_time_start_seconds": start / source.fps,
            "source_time_end_seconds": end / source.fps}

def encode_input(source: str | Path, destination: str | Path, *,
                 config: PipelineConfig = DEFAULT_CONFIG) -> tuple[VideoProbe, VideoProbe, dict[str, Any]]:
    config.validate(); source_probe = probe_video(source)
    if min(abs(source_probe.fps - 25), abs(source_probe.fps - 30)) > 0.01:
        raise ValueError("DarkAct source FPS must be 25 or 30")
    if (source_probe.width, source_probe.height) != (320, 240):
        raise ValueError("DarkAct thermal source must be 320x240")
    window = plan_temporal_window(source_probe, config=config)
    trim = (f"trim=start_frame={window['source_frame_start_inclusive']}:"
            f"end_frame={window['source_frame_end_exclusive']},")
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(source),
        "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
        "-vf", f"{trim}setpts=N/({source_probe.fps}*TB),format=yuv420p", "-fps_mode", "passthrough",
        "-frames:v", str(window["output_num_frames"]), *_encoder(config, config.input_crf), str(destination)]
    probe = _run(command, Path(destination))
    if (probe.width, probe.height, probe.num_frames) != (320, 240, window["output_num_frames"]):
        raise ValueError("Input violates frame/geometry contract")
    if abs(probe.fps - source_probe.fps) > 0.01 or probe.audio_streams or probe.data_streams:
        raise ValueError("Input violates stream/timing contract")
    return source_probe, probe, window

def render_label_panel(label: str, *, height: int, destination: str | Path,
                       config: PipelineConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    config.validate(); normalized = " ".join(label.split())
    if not normalized:
        raise ValueError("invalid publisher label")
    panel = Image.new("RGB", (config.panel_width, height), "black"); draw = ImageDraw.Draw(panel)
    heading = ImageFont.load_default(size=15); body = ImageFont.load_default(size=20)
    draw.text((20, 42), "PUBLISHER ACTION", fill=(191, 200, 216), font=heading)
    draw.line((20, 74, config.panel_width - 20, 74), fill=(75, 85, 99), width=1)
    words, lines, current = normalized.split(), [], ""
    for word in words:
        proposed = word if not current else f"{current} {word}"
        if draw.textbbox((0, 0), proposed, font=body)[2] <= config.panel_width - 40: current = proposed
        else: lines.append(current); current = word
    if current: lines.append(current)
    if len(lines) > 3: raise ValueError("publisher label does not fit panel")
    y = 104
    for line in lines: draw.text((20, y), line, fill="white", font=body); y += 28
    panel.save(destination)
    return {"publisher_label": normalized, "panel_width": config.panel_width,
            "panel_height": height, "layout": "right-side-separate-panel", "font_source": "Pillow embedded default"}

def encode_target(input_video: str | Path, panel_png: str | Path, destination: str | Path, *,
                  config: PipelineConfig = DEFAULT_CONFIG) -> VideoProbe:
    config.validate(); probe = probe_video(input_video)
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(input_video),
        "-loop", "1", "-framerate", f"{probe.fps:.12g}", "-i", str(panel_png),
        "-filter_complex", "[0:v:0][1:v:0]hstack=inputs=2[v]", "-map", "[v]", "-an", "-sn", "-dn",
        "-map_metadata", "-1", "-map_chapters", "-1", "-frames:v", str(probe.num_frames),
        *_encoder(config, config.target_crf), str(destination)]
    target = _run(command, Path(destination))
    if (target.width, target.height, target.num_frames) != (probe.width + config.panel_width, probe.height, probe.num_frames):
        raise ValueError("Target violates panel geometry or frame count")
    if abs(target.fps - probe.fps) > 0.01 or abs(target.duration_seconds - probe.duration_seconds) > 1 / probe.fps:
        raise ValueError("Target does not preserve the selected sample timeline")
    return target

def audit_pair(input_video: str | Path, target_video: str | Path, *,
               config: PipelineConfig = DEFAULT_CONFIG) -> dict[str, Any]:
    left, right = probe_video(input_video), probe_video(target_video)
    if (right.width, right.height, right.num_frames) != (left.width + config.panel_width, left.height, left.num_frames):
        raise ValueError("Input/Target geometry or frame count differs from contract")
    if abs(left.fps - right.fps) > 0.01: raise ValueError("Input/Target FPS differs")
    graph = f"[1:v]crop={left.width}:{left.height}:0:0[t];[0:v][t]psnr"
    result = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(input_video), "-i",
        str(target_video), "-filter_complex", graph, "-f", "null", "-"], capture_output=True, text=True)
    match = PSNR.search(result.stderr)
    if result.returncode or match is None: raise ValueError("cannot audit preserved thermal region")
    psnr = math.inf if match.group(1) == "inf" else float(match.group(1))
    if math.isfinite(psnr) and psnr < 40: raise ValueError(f"thermal region PSNR too low: {psnr}")
    return {"input": left.media_dict("input_video.mp4"), "target": right.media_dict("target_video.mp4"),
            "preserved_thermal_region_psnr_db": "inf" if not math.isfinite(psnr) else psnr, "valid": True}
