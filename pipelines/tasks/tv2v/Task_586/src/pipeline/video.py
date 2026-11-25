from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .config import DEFAULT_CONFIG, PipelineConfig


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: Fraction
    num_frames: int
    duration_seconds: float
    codec_name: str
    pixel_format: str
    video_streams: int
    audio_streams: int
    data_streams: int

    def media_dict(self, filename: str) -> dict[str, object]:
        return {
            "file": filename,
            "width": self.width,
            "height": self.height,
            "fps": float(self.fps),
            "num_frames": self.num_frames,
        }


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def probe_video(path: str | Path) -> VideoProbe:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ]
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    videos = [stream for stream in streams if stream.get("codec_type") == "video"]
    audios = [stream for stream in streams if stream.get("codec_type") == "audio"]
    data = [stream for stream in streams if stream.get("codec_type") == "data"]
    if len(videos) != 1:
        raise ValueError(f"expected one video stream in {path}")
    stream = videos[0]
    frame_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    if frame_text in {None, "N/A"}:
        raise ValueError(f"could not count frames in {path}")
    rate_text = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
    fps = Fraction(rate_text)
    if fps <= 0:
        raise ValueError(f"invalid frame rate in {path}")
    duration_text = stream.get("duration") or payload.get("format", {}).get("duration")
    duration = float(duration_text) if duration_text not in {None, "N/A"} else int(frame_text) / float(fps)
    return VideoProbe(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=fps,
        num_frames=int(frame_text),
        duration_seconds=duration,
        codec_name=str(stream.get("codec_name", "")),
        pixel_format=str(stream.get("pix_fmt", "")),
        video_streams=len(videos),
        audio_streams=len(audios),
        data_streams=len(data),
    )


def decoded_frame_hashes(path: str | Path, *, start_frame: int = 0) -> list[str]:
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path)]
    if start_frame:
        command += ["-vf", f"select=gte(n\\,{start_frame}),setpts=N/FRAME_RATE/TB"]
    command += ["-an", "-f", "framemd5", "-"]
    output = run(command).stdout
    hashes = []
    for line in output.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            raise ValueError("unexpected framemd5 output")
        hashes.append(f"{fields[4]}:{fields[5]}")
    return hashes


def validate_normalized_probe(
    probe: VideoProbe,
    *,
    expected_frames: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    if (
        probe.video_streams != 1
        or probe.audio_streams != 0
        or probe.data_streams != 0
        or probe.codec_name != config.codec
        or probe.pixel_format != config.pixel_format
        or probe.width != config.width
        or probe.height != config.height
        or probe.fps != Fraction(config.fps, 1)
        or probe.num_frames != expected_frames
    ):
        raise ValueError(f"normalized media contract mismatch: {probe}")


def encode_pair(
    source: str | Path,
    *,
    start_seconds: float,
    target_frames: int,
    split_frame: int,
    input_path: str | Path,
    target_path: str | Path,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[VideoProbe, VideoProbe]:
    config.validate()
    source_probe = probe_video(source)
    requested_end = start_seconds + target_frames / config.fps
    if start_seconds < 0 or requested_end > source_probe.duration_seconds + 0.20:
        raise ValueError("continuous source does not contain the requested sentence window")
    if not 0 < split_frame < target_frames:
        raise ValueError("invalid suffix split frame")
    input_path = Path(input_path)
    target_path = Path(target_path)
    force_keyframe_seconds = split_frame / config.fps
    filter_graph = (
        f"fps={config.fps}:round=near,"
        f"scale={config.width}:{config.height}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={config.width}:{config.height}:(ow-iw)/2:(oh-ih)/2:black,"
        "setsar=1,setpts=N/(FRAME_RATE*TB)"
    )
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_seconds:.9f}",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-vf",
            filter_graph,
            "-frames:v",
            str(target_frames),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            config.pixel_format,
            "-threads",
            "1",
            "-force_key_frames",
            f"{force_keyframe_seconds:.9f}",
            "-x264-params",
            "scenecut=0:open-gop=0",
            "-movflags",
            "+faststart",
            "-y",
            str(target_path),
        ]
    )
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{force_keyframe_seconds:.9f}",
            "-i",
            str(target_path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-c:v",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            "-y",
            str(input_path),
        ]
    )
    target_probe = probe_video(target_path)
    input_probe = probe_video(input_path)
    validate_normalized_probe(target_probe, expected_frames=target_frames, config=config)
    validate_normalized_probe(
        input_probe, expected_frames=target_frames - split_frame, config=config
    )
    target_suffix = decoded_frame_hashes(target_path, start_frame=split_frame)
    input_hashes = decoded_frame_hashes(input_path)
    if target_suffix != input_hashes:
        raise ValueError("Input decoded frames are not the exact Target suffix")
    return input_probe, target_probe
