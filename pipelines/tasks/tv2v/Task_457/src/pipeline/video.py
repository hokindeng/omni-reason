"""FFmpeg-backed complete-video probing and deterministic Target rendering."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from PIL import Image

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import Candidate
from .render import render_frame


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    fps_ratio: str
    num_frames: int
    duration_seconds: float
    codec_name: str
    pixel_format: str
    audio_stream_count: int

    def metadata(self, *, role: str) -> dict[str, object]:
        return {
            "file": f"{role}_video.mp4",
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def require_ffmpeg() -> None:
    for command in ("ffmpeg", "ffprobe"):
        if shutil.which(command) is None:
            raise FileNotFoundError(f"required executable is missing: {command}")


def probe_video(path: str | Path) -> VideoProbe:
    require_ffmpeg()
    source = Path(path)
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    value = json.loads(result.stdout)
    videos = [item for item in value.get("streams", []) if item.get("codec_type") == "video"]
    audio = [item for item in value.get("streams", []) if item.get("codec_type") == "audio"]
    if len(videos) != 1:
        raise ValueError("source must contain exactly one video stream")
    stream = videos[0]
    ratio = str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "")
    if ratio in {"", "0/0"}:
        raise ValueError("video FPS is unavailable")
    fps = float(Fraction(ratio))
    frames_raw = stream.get("nb_frames")
    if frames_raw in {None, "N/A"}:
        raise ValueError("video frame count is unavailable")
    duration_raw = stream.get("duration") or value.get("format", {}).get("duration")
    probe = VideoProbe(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=fps,
        fps_ratio=ratio,
        num_frames=int(frames_raw),
        duration_seconds=float(duration_raw),
        codec_name=str(stream.get("codec_name") or ""),
        pixel_format=str(stream.get("pix_fmt") or ""),
        audio_stream_count=len(audio),
    )
    if min(probe.width, probe.height, probe.fps, probe.num_frames, probe.duration_seconds) <= 0:
        raise ValueError("video probe contains non-positive media facts")
    if probe.audio_stream_count != 0:
        raise ValueError("CLEVRER source unexpectedly contains audio")
    return probe


def _read_exact(handle: object, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = handle.read(remaining)  # type: ignore[attr-defined]
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def render_target_video(
    source: str | Path,
    destination: str | Path,
    *,
    candidate: Candidate,
    probe: VideoProbe,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> VideoProbe:
    config.validate()
    require_ffmpeg()
    source_path = Path(source)
    destination_path = Path(destination)
    frame_bytes = probe.width * probe.height * 3
    decoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source_path),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{probe.width}x{probe.height}",
            "-r",
            probe.fps_ratio,
            "-i",
            "pipe:0",
            "-an",
            "-map_metadata",
            "-1",
            "-c:v",
            config.output_codec,
            "-preset",
            config.output_preset,
            "-crf",
            str(config.output_crf),
            "-pix_fmt",
            config.output_pixel_format,
            "-threads",
            str(config.output_threads),
            "-bf",
            "0",
            "-movflags",
            "+faststart",
            "-y",
            str(destination_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if decoder.stdout is None or encoder.stdin is None:
        raise RuntimeError("failed to open FFmpeg pipes")
    frame_count = 0
    try:
        while True:
            payload = _read_exact(decoder.stdout, frame_bytes)
            if not payload:
                break
            if len(payload) != frame_bytes:
                raise ValueError("decoder returned a partial RGB frame")
            image = Image.frombytes("RGB", (probe.width, probe.height), payload)
            rendered = render_frame(
                image,
                candidate=candidate,
                frame_index=frame_count,
                num_frames=probe.num_frames,
                config=config,
            )
            encoder.stdin.write(rendered.tobytes())
            frame_count += 1
        decoder.stdout.close()
        encoder.stdin.close()
        decoder_error = (decoder.stderr.read() if decoder.stderr is not None else b"").decode("utf-8", "replace")
        encoder_error = (encoder.stderr.read() if encoder.stderr is not None else b"").decode("utf-8", "replace")
        decoder_status = decoder.wait()
        encoder_status = encoder.wait()
        if decoder_status != 0:
            raise RuntimeError(f"FFmpeg decode failed: {decoder_error.strip()}")
        if encoder_status != 0:
            raise RuntimeError(f"FFmpeg encode failed: {encoder_error.strip()}")
    except BaseException:
        decoder.kill()
        encoder.kill()
        decoder.wait()
        encoder.wait()
        raise
    if frame_count != probe.num_frames:
        raise ValueError(
            f"decoded frame count {frame_count} differs from probe {probe.num_frames}"
        )
    target_probe = probe_video(destination_path)
    if (
        target_probe.width,
        target_probe.height,
        target_probe.num_frames,
    ) != (probe.width, probe.height, probe.num_frames):
        raise ValueError("Target geometry/frame count differs from Input")
    if abs(target_probe.fps - probe.fps) > 1e-6:
        raise ValueError("Target FPS differs from Input")
    return target_probe
