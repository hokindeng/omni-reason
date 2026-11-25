"""Exact decoded-frame probing, splitting, and auditing for Task 234."""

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
    fps_fraction: Fraction
    num_frames: int
    codec_name: str
    pixel_format: str

    @property
    def fps(self) -> float:
        return float(self.fps_fraction)

    @property
    def fps_expression(self) -> str:
        return f"{self.fps_fraction.numerator}/{self.fps_fraction.denominator}"

    def media_dict(self, filename: str) -> dict[str, object]:
        return {
            "file": filename,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"command failed ({result.returncode}): {detail}")
    return result


def probe_video(path: str | Path) -> VideoProbe:
    source = Path(path)
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            (
                "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames,"
                "nb_frames,codec_name,pix_fmt"
            ),
            "-of",
            "json",
            str(source),
        ]
    )
    value = json.loads(result.stdout)
    streams = value.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream in {source}")
    stream = streams[0]
    frame_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    if frame_text in (None, "N/A"):
        raise ValueError(f"ffprobe did not report decoded frame count for {source}")
    fps_text = stream.get("avg_frame_rate")
    if not fps_text or fps_text == "0/0":
        fps_text = stream.get("r_frame_rate")
    fps = Fraction(str(fps_text))
    probe = VideoProbe(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps_fraction=fps,
        num_frames=int(frame_text),
        codec_name=str(stream.get("codec_name") or "unknown"),
        pixel_format=str(stream.get("pix_fmt") or "unknown"),
    )
    if min(probe.width, probe.height, probe.num_frames) <= 0 or probe.fps <= 0:
        raise ValueError(f"invalid media properties for {source}: {probe}")
    return probe


def canonical_dimension(value: int) -> int:
    if value <= 0:
        raise ValueError("media dimension must be positive")
    return value + (value % 2)


def _render_odd_yuv420_segment(source, target, *, start_frame, end_frame, source_probe, config):
    """Extend only out-of-source plane edges; preserve every native YUV sample."""
    from tempfile import TemporaryFile

    if source_probe.pixel_format != "yuv420p":
        raise ValueError("odd-size exact padding requires native yuv420p input")
    width, height = source_probe.width, source_probe.height
    output_width, output_height = canonical_dimension(width), canonical_dimension(height)
    chroma_width, chroma_height = (width + 1) // 2, (height + 1) // 2
    frame_bytes = width * height + 2 * chroma_width * chroma_height
    decoder_command = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(source),
        "-map", "0:v:0", "-an", "-vf",
        f"trim=start_frame={start_frame}:end_frame={end_frame}",
        "-vsync", "0", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-",
    ]
    encoder_command = [
        "ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo",
        "-pix_fmt", "yuv420p", "-s:v", f"{output_width}x{output_height}",
        "-r", source_probe.fps_expression, "-i", "-", "-an",
        "-c:v", config.video_codec, "-crf", str(config.video_crf),
        "-preset", config.video_preset, "-pix_fmt", config.video_pixel_format,
        "-threads", str(config.video_threads), "-movflags", "+faststart",
        "-y", str(target),
    ]
    with TemporaryFile() as decoder_log, TemporaryFile() as encoder_log:
        decoder = subprocess.Popen(decoder_command, stdout=subprocess.PIPE, stderr=decoder_log)
        encoder = subprocess.Popen(encoder_command, stdin=subprocess.PIPE, stderr=encoder_log)
        try:
            for _ in range(end_frame - start_frame):
                frame = decoder.stdout.read(frame_bytes)
                if len(frame) != frame_bytes:
                    raise ValueError("source ended before the selected native frame window")
                # Chroma dimensions already equal the even-size target dimensions.
                # Padding the luma edge avoids replacing a shared edge chroma sample.
                last_row = b""
                for row in range(height):
                    native = frame[row * width:(row + 1) * width]
                    last_row = native + native[-1:] * (output_width - width)
                    encoder.stdin.write(last_row)
                for _ in range(output_height - height):
                    encoder.stdin.write(last_row)
                encoder.stdin.write(frame[width * height:])
            if decoder.stdout.read(1):
                raise ValueError("source decoder returned more than the selected frame window")
            decoder.stdout.close()
            encoder.stdin.close()
            decoder_rc = decoder.wait(timeout=60)
            encoder_rc = encoder.wait(timeout=60)
            if decoder_rc or encoder_rc:
                decoder_log.seek(0); encoder_log.seek(0)
                raise RuntimeError((decoder_log.read() + encoder_log.read()).decode("utf-8", errors="replace"))
        finally:
            for process in (decoder, encoder):
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait()
            if decoder.stdout and not decoder.stdout.closed:
                decoder.stdout.close()
            if encoder.stdin and not encoder.stdin.closed:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    # The stopped encoder must not mask the original failure.
                    pass


def render_segment(
    source: str | Path,
    target: str | Path,
    *,
    start_frame: int,
    end_frame: int,
    source_probe: VideoProbe,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> VideoProbe:
    config.validate()
    if not (0 <= start_frame < end_frame <= source_probe.num_frames):
        raise ValueError("invalid source-frame segment")
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    frame_filter = (
        f"trim=start_frame={start_frame}:end_frame={end_frame},"
        f"setpts=N/({source_probe.fps_expression}*TB),"
        "pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:color=black,"
        f"format={config.video_pixel_format}"
    )
    if source_probe.width % 2 or source_probe.height % 2:
        _render_odd_yuv420_segment(source, target_path, start_frame=start_frame, end_frame=end_frame, source_probe=source_probe, config=config)
    else:
        _run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-vf",
                frame_filter,
                "-r",
                source_probe.fps_expression,
                "-c:v",
                config.video_codec,
                "-crf",
                str(config.video_crf),
                "-preset",
                config.video_preset,
                "-pix_fmt",
                config.video_pixel_format,
                "-threads",
                str(config.video_threads),
                "-movflags",
                "+faststart",
                "-y",
                str(target_path),
            ]
        )
    observed = probe_video(target_path)
    expected_frames = end_frame - start_frame
    if (
        observed.width != canonical_dimension(source_probe.width)
        or observed.height != canonical_dimension(source_probe.height)
        or observed.fps_fraction != source_probe.fps_fraction
        or observed.num_frames != expected_frames
        or observed.codec_name != "h264"
        or observed.pixel_format != config.video_pixel_format
    ):
        raise ValueError(
            "rendered segment mismatch: expected canonical "
            f"{canonical_dimension(source_probe.width)}x"
            f"{canonical_dimension(source_probe.height)} "
            f"{source_probe.fps_expression}fps/{expected_frames} frames, observed {observed}"
        )
    return observed


def decoded_frame_md5(
    path: str | Path,
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
    crop_width: int | None = None,
    crop_height: int | None = None,
) -> list[str]:
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path)]
    filters: list[str] = []
    if start_frame is not None or end_frame is not None:
        if start_frame is None or end_frame is None or start_frame >= end_frame:
            raise ValueError("both valid frame bounds are required")
        filters.extend(
            [
                f"trim=start_frame={start_frame}:end_frame={end_frame}",
                "setpts=PTS-STARTPTS",
            ]
        )
    if crop_width is not None or crop_height is not None:
        if crop_width is None or crop_height is None:
            raise ValueError("both crop dimensions are required")
        if crop_width <= 0 or crop_height <= 0:
            raise ValueError("crop dimensions must be positive")
        filters.append(f"crop={crop_width}:{crop_height}:0:0:exact=1")
    if filters:
        command.extend(["-vf", ",".join(filters)])
    command.extend(["-an", "-pix_fmt", "rgb24", "-f", "framemd5", "-"])
    result = _run(command)
    hashes: list[str] = []
    for line in result.stdout.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 6:
            raise ValueError(f"malformed framemd5 line: {line}")
        hashes.append(fields[-1])
    if not hashes:
        raise ValueError(f"no decoded frame hashes for {path}")
    return hashes
