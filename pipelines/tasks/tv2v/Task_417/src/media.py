"""Video probing, canonical transcoding, and HUD rendering."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from . import config


def _run(command: list[str], *, input_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(command, input=input_bytes, check=True, capture_output=True)


def probe_video(path: Path, *, count_frames: bool = False) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
    ]
    if count_frames:
        command.append("-count_frames")
    command.extend(
        [
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames",
            "-of",
            "json",
            str(path),
        ]
    )
    value = json.loads(_run(command).stdout)
    streams = value.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    stream = streams[0]
    numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
    if denominator == 0:
        raise ValueError(f"invalid frame rate: {path}")
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    if not frames or frames == "N/A":
        raise ValueError(f"frame count unavailable: {path}")
    return {
        "codec": stream["codec_name"],
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": numerator / denominator,
        "num_frames": int(frames),
    }


def transcode_input(source: Path, destination: Path) -> dict[str, Any]:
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
            "-map_metadata",
            "-1",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-threads",
            "1",
            str(destination),
        ]
    )
    return probe_video(destination, count_frames=True)

def render_target(
    input_path: Path,
    destination: Path,
    amplitudes: list[dict[str, float]],
    media: dict[str, Any],
) -> dict[str, Any]:
    width = int(media["width"])
    height = int(media["height"])
    fps = float(media["fps"])
    frame_bytes = width * height * 3
    decoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(input_path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
    )
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height + config.HUD_HEIGHT}",
            "-r",
            f"{fps:.12g}",
            "-i",
            "pipe:0",
            "-an",
            "-map_metadata",
            "-1",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-threads",
            "1",
            str(destination),
        ],
        stdin=subprocess.PIPE,
    )
    assert decoder.stdout is not None
    assert encoder.stdin is not None
    title_font = ImageFont.load_default(size=28)
    detail_font = ImageFont.load_default(size=20)
    try:
        for index, amplitude_record in enumerate(amplitudes):
            payload = decoder.stdout.read(frame_bytes)
            if len(payload) != frame_bytes:
                raise ValueError(f"input ended before frame {index}")
            source = Image.frombytes("RGB", (width, height), payload)
            canvas = Image.new("RGB", (width, height + config.HUD_HEIGHT), (12, 18, 28))
            canvas.paste(source, (0, 0))
            draw = ImageDraw.Draw(canvas)
            amplitude = float(amplitude_record["amplitude"])
            draw.text((24, height + 14), "AMPLITUDE", font=title_font, fill=(224, 231, 239))
            bar_left, bar_top, bar_right, bar_bottom = 24, height + 54, width - 88, height + 80
            draw.rounded_rectangle((bar_left, bar_top, bar_right, bar_bottom), radius=8, fill=(51, 65, 85))
            fill_right = bar_left + round((bar_right - bar_left) * amplitude)
            if fill_right > bar_left:
                draw.rounded_rectangle((bar_left, bar_top, fill_right, bar_bottom), radius=8, fill=config.AMPLITUDE_COLOR)
            draw.text((width - 76, height + 53), f"{amplitude * 100:3.0f}%", font=detail_font, fill=(255, 255, 255))
            encoder.stdin.write(canvas.tobytes())
        if decoder.stdout.read(1):
            raise ValueError("input contains more frames than the trajectory")
    finally:
        decoder.stdout.close()
        encoder.stdin.close()
    decoder_code = decoder.wait()
    encoder_code = encoder.wait()
    if decoder_code or encoder_code:
        raise subprocess.CalledProcessError(decoder_code or encoder_code, "ffmpeg")
    return probe_video(destination, count_frames=True)
