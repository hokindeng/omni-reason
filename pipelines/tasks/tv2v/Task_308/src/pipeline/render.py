"""Deterministic timing, normalization, counter/ring rendering, and media I/O."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import OUTPUT_FPS, OUTPUT_HEIGHT, OUTPUT_WIDTH
from .source import Cycle


@dataclass(frozen=True)
class SourceMediaFacts:
    width: int
    height: int
    fps_fraction: str
    fps: float
    num_frames: int


@dataclass(frozen=True)
class MappedCycle:
    source_start: int
    source_end: int
    output_start: int
    output_end: int


@dataclass(frozen=True)
class RenderState:
    count: int
    active_cycle_index: int | None
    progress: float | None

    @property
    def idle(self) -> bool:
        return self.active_cycle_index is None


@dataclass(frozen=True)
class OverlayLayout:
    left: int
    top: int
    right: int
    bottom: int
    radius: int
    ring_left: int
    ring_top: int
    ring_size: int
    ring_width: int
    font_size: int


def probe_source(ffprobe: str, path: Path) -> SourceMediaFacts:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    stream = streams[0]
    raw_rate = stream.get("avg_frame_rate")
    if raw_rate in {None, "0/0", "N/A"}:
        raw_rate = stream.get("r_frame_rate")
    rate = Fraction(str(raw_rate))
    if rate <= 0:
        raise ValueError(f"Source FPS is unavailable: {path}")
    raw_frames = stream.get("nb_read_frames")
    if not isinstance(raw_frames, str) or not raw_frames.isdigit():
        raw_frames = stream.get("nb_frames")
    if not isinstance(raw_frames, str) or not raw_frames.isdigit():
        raise ValueError(f"Decoded source frame count is unavailable: {path}")
    frames = int(raw_frames)
    width = int(stream["width"])
    height = int(stream["height"])
    if min(width, height, frames) <= 0:
        raise ValueError(f"Invalid source media facts: {path}")
    return SourceMediaFacts(
        width=width,
        height=height,
        fps_fraction=f"{rate.numerator}/{rate.denominator}",
        fps=float(rate),
        num_frames=frames,
    )


def output_frame_count(source: SourceMediaFacts) -> int:
    return max(1, int(round(source.num_frames * OUTPUT_FPS / source.fps)))


def selected_source_indices(source_frames: int, output_frames: int) -> tuple[int, ...]:
    if min(source_frames, output_frames) <= 0:
        raise ValueError("Frame counts must be positive")
    return tuple(
        min(source_frames - 1, index * source_frames // output_frames)
        for index in range(output_frames)
    )


def _map_label(label: int, source_frames: int, output_frames: int) -> int:
    if not 0 <= label <= source_frames:
        raise ValueError(
            f"Official boundary {label} is outside [0, {source_frames}]"
        )
    mapped = math.ceil(label / source_frames * output_frames)
    return min(mapped, output_frames - 1)


def map_cycles(
    cycles: tuple[Cycle, ...],
    *,
    source_frames: int,
    output_frames: int,
) -> tuple[MappedCycle, ...]:
    mapped = tuple(
        MappedCycle(
            source_start=cycle.start,
            source_end=cycle.end,
            output_start=_map_label(cycle.start, source_frames, output_frames),
            output_end=_map_label(cycle.end, source_frames, output_frames),
        )
        for cycle in cycles
    )
    previous_end = -1
    for index, cycle in enumerate(mapped):
        if cycle.output_start > cycle.output_end:
            raise ValueError(f"Mapped cycle {index} has reversed boundaries")
        if cycle.output_end <= previous_end:
            raise ValueError(
                "Two GT completions collapse onto the same output frame; "
                "the frozen output FPS cannot represent exact +1 transitions"
            )
        if cycle.output_start < previous_end:
            raise ValueError(f"Mapped cycle {index} overlaps the previous cycle")
        previous_end = cycle.output_end
    return mapped


def state_for_frame(
    frame_index: int,
    cycles: tuple[MappedCycle, ...],
) -> RenderState:
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    count = sum(cycle.output_end <= frame_index for cycle in cycles)
    completing = [
        index for index, cycle in enumerate(cycles)
        if cycle.output_end == frame_index
    ]
    if len(completing) > 1:
        raise ValueError("More than one cycle completes on one output frame")
    if completing:
        return RenderState(
            count=count,
            active_cycle_index=completing[0],
            progress=1.0,
        )
    active = [
        (index, cycle)
        for index, cycle in enumerate(cycles)
        if cycle.output_start <= frame_index < cycle.output_end
    ]
    if len(active) > 1:
        raise ValueError("More than one cycle is active on one output frame")
    if not active:
        return RenderState(count=count, active_cycle_index=None, progress=None)
    index, cycle = active[0]
    span = cycle.output_end - cycle.output_start
    progress = 1.0 if span == 0 else (frame_index - cycle.output_start) / span
    return RenderState(
        count=count,
        active_cycle_index=index,
        progress=float(progress),
    )


def overlay_layout(width: int = OUTPUT_WIDTH, height: int = OUTPUT_HEIGHT) -> OverlayLayout:
    if (width, height) != (OUTPUT_WIDTH, OUTPUT_HEIGHT):
        raise ValueError("Task 308 uses frozen 640x360 output geometry")
    plate_width = 220
    plate_height = 58
    left = (width - plate_width) // 2
    top = height - plate_height - 12
    ring_size = 38
    return OverlayLayout(
        left=left,
        top=top,
        right=left + plate_width,
        bottom=top + plate_height,
        radius=14,
        ring_left=left + plate_width - ring_size - 12,
        ring_top=top + (plate_height - ring_size) // 2,
        ring_size=ring_size,
        ring_width=5,
        font_size=28,
    )


def overlay_mask(width: int = OUTPUT_WIDTH, height: int = OUTPUT_HEIGHT) -> np.ndarray:
    layout = overlay_layout(width, height)
    mask = np.zeros((height, width), dtype=np.bool_)
    mask[layout.top:layout.bottom, layout.left:layout.right] = True
    return mask


def draw_overlay(
    frame: np.ndarray,
    *,
    state: RenderState,
    total_count: int,
) -> np.ndarray:
    if frame.shape != (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3):
        raise ValueError(f"Unexpected normalized frame shape: {frame.shape}")
    if not 0 <= state.count <= total_count:
        raise ValueError("Counter state is outside the official repetition range")
    layout = overlay_layout()
    base = Image.fromarray(frame, mode="RGB").convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle(
        (layout.left, layout.top, layout.right - 1, layout.bottom - 1),
        radius=layout.radius,
        fill=(9, 14, 24, 224),
        outline=(255, 255, 255, 72),
        width=1,
    )
    font = ImageFont.load_default(size=layout.font_size)
    text = f"COUNT {state.count}"
    text_box = draw.textbbox((0, 0), text, font=font, stroke_width=1)
    text_height = text_box[3] - text_box[1]
    draw.text(
        (
            layout.left + 17,
            layout.top + (layout.bottom - layout.top - text_height) // 2 - text_box[1],
        ),
        text,
        font=font,
        fill=(255, 255, 255, 255),
        stroke_width=1,
        stroke_fill=(255, 255, 255, 255),
    )
    ring_box = (
        layout.ring_left,
        layout.ring_top,
        layout.ring_left + layout.ring_size - 1,
        layout.ring_top + layout.ring_size - 1,
    )
    draw.ellipse(
        ring_box,
        outline=(126, 139, 157, 235),
        width=layout.ring_width,
    )
    if state.progress is None:
        center_x = layout.ring_left + layout.ring_size // 2
        center_y = layout.ring_top + layout.ring_size // 2
        draw.line(
            (center_x - 8, center_y, center_x + 8, center_y),
            fill=(255, 255, 255, 255),
            width=3,
        )
    else:
        progress = min(1.0, max(0.0, state.progress))
        if progress > 0:
            draw.arc(
                ring_box,
                start=-90,
                end=-90 + int(round(360 * progress)),
                fill=(34, 211, 238, 255),
                width=layout.ring_width,
            )
    return np.asarray(Image.alpha_composite(base, layer).convert("RGB"))


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected one RGB source frame")
    source_height, source_width = frame.shape[:2]
    scale = min(OUTPUT_WIDTH / source_width, OUTPUT_HEIGHT / source_height)
    resized_width = max(1, min(OUTPUT_WIDTH, int(round(source_width * scale))))
    resized_height = max(1, min(OUTPUT_HEIGHT, int(round(source_height * scale))))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    canvas = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
    left = (OUTPUT_WIDTH - resized_width) // 2
    top = (OUTPUT_HEIGHT - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas


class NativeFrameDecoder:
    def __init__(self, ffmpeg: str, source: Path, facts: SourceMediaFacts):
        self.facts = facts
        self.frame_bytes = facts.width * facts.height * 3
        self.process = subprocess.Popen(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-noautorotate",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-vsync",
                "0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def __iter__(self) -> Iterator[np.ndarray]:
        if self.process.stdout is None or self.process.stderr is None:
            raise RuntimeError("FFmpeg decoder stdout is unavailable")
        count = 0
        try:
            while True:
                data = self.process.stdout.read(self.frame_bytes)
                if not data:
                    break
                while len(data) < self.frame_bytes:
                    block = self.process.stdout.read(self.frame_bytes - len(data))
                    if not block:
                        raise RuntimeError("FFmpeg returned a partial RGB frame")
                    data += block
                count += 1
                yield np.frombuffer(data, dtype=np.uint8).reshape(
                    self.facts.height,
                    self.facts.width,
                    3,
                )
            self.process.stdout.close()
            stderr = self.process.stderr.read().decode("utf-8", errors="replace")
            code = self.process.wait()
            self.process.stderr.close()
            if code != 0:
                raise RuntimeError(f"FFmpeg decode failed: {stderr.strip()}")
            if count != self.facts.num_frames:
                raise ValueError(
                    f"Decoded {count} frames; ffprobe counted {self.facts.num_frames}"
                )
        finally:
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait()
            if not self.process.stdout.closed:
                self.process.stdout.close()
            if not self.process.stderr.closed:
                self.process.stderr.close()


class RawVideoEncoder:
    def __init__(self, ffmpeg: str, destination: Path):
        self.destination = destination
        self.process = subprocess.Popen(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
                "-framerate",
                f"{OUTPUT_FPS:g}",
                "-i",
                "pipe:0",
                "-map_metadata",
                "-1",
                "-an",
                "-vf",
                (
                    "scale=in_range=full:out_range=tv:out_color_matrix=bt709:"
                    "flags=accurate_rnd+full_chroma_int,format=yuv444p"
                ),
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "0",
                "-pix_fmt",
                "yuv444p",
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-threads",
                "1",
                "-x264-params",
                "keyint=30:min-keyint=30:scenecut=0:"
                "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                "-movflags",
                "+faststart",
                "-video_track_timescale",
                "90000",
                str(destination),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3):
            raise ValueError(f"Unexpected encoder frame shape: {frame.shape}")
        if self.process.stdin is None:
            raise RuntimeError("FFmpeg encoder stdin is unavailable")
        self.process.stdin.write(frame.tobytes())

    def finish(self) -> None:
        if self.process.stdin is None or self.process.stderr is None:
            raise RuntimeError("FFmpeg encoder pipes are unavailable")
        self.process.stdin.close()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace")
        code = self.process.wait()
        self.process.stderr.close()
        if code != 0:
            raise RuntimeError(
                f"FFmpeg encode failed for {self.destination.name}: {stderr.strip()}"
            )

    def terminate(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.process.stdin is not None and not self.process.stdin.closed:
            self.process.stdin.close()
        if self.process.stderr is not None and not self.process.stderr.closed:
            self.process.stderr.close()


def probe_output(ffprobe: str, path: Path) -> dict[str, object]:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    streams = json.loads(result.stdout).get("streams", [])
    video = [item for item in streams if item.get("codec_type") == "video"]
    audio = [item for item in streams if item.get("codec_type") == "audio"]
    if len(video) != 1 or audio:
        raise ValueError(f"Expected one video stream and no audio: {path}")
    stream = video[0]
    return {
        "codec_name": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "color_range": stream.get("color_range"),
        "color_space": stream.get("color_space"),
        "color_transfer": stream.get("color_transfer"),
        "color_primaries": stream.get("color_primaries"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(Fraction(stream["avg_frame_rate"])),
        "num_frames": int(stream["nb_frames"]),
    }
