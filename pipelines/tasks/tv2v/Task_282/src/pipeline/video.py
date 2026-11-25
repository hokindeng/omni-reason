"""Deterministic clip encoding, action-card rendering, and decoded audits."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import ActionClip
from .source import SourceObject

ANIMATION_P99_ABS_RGB_LIMIT = 32.0


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    duration_seconds: float
    codec_name: str
    pixel_format: str
    color_range: str
    video_streams: int
    audio_streams: int
    data_streams: int

    def media_dict(self, file_name: str) -> dict[str, int | float | str]:
        return {
            "file": file_name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


@dataclass(frozen=True)
class OverlayEvent:
    event_index: int
    narration_id: str
    action_text: str
    input_start_frame: int
    input_stop_frame: int
    target_freeze_start_frame: int
    target_freeze_stop_frame: int
    target_resume_frame: int

    def metadata_dict(
        self,
        *,
        config: PipelineConfig = DEFAULT_CONFIG,
    ) -> dict[str, Any]:
        return {
            "event_index": self.event_index,
            "narration_id": self.narration_id,
            "action_text": self.action_text,
            "input_action_frame_range": [
                self.input_start_frame,
                self.input_stop_frame,
            ],
            "target_freeze_frame_range": [
                self.target_freeze_start_frame,
                self.target_freeze_stop_frame,
            ],
            "target_resume_frame": self.target_resume_frame,
            "card": action_card_spec(self.action_text, config=config),
        }


def _rate(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(path: str | Path) -> VideoProbe:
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
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ValueError(f"ffprobe failed for {source}: {result.stderr.strip()}")
    try:
        payload = json.loads(result.stdout)
        streams = payload["streams"]
        video_stream_values = [
            stream for stream in streams if stream.get("codec_type") == "video"
        ]
        if len(video_stream_values) != 1:
            raise ValueError("media must contain exactly one video stream")
        video = video_stream_values[0]
        duration = float(video.get("duration") or payload["format"]["duration"])
        fps = _rate(video.get("avg_frame_rate")) or _rate(video.get("r_frame_rate"))
        width, height = int(video["width"]), int(video["height"])
        frame_text = video.get("nb_frames")
        frames = (
            int(frame_text)
            if frame_text not in (None, "N/A")
            else round(duration * fps)
        )
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"ffprobe returned incomplete media data for {source}"
        ) from exc
    if not all(
        math.isfinite(value) and value > 0
        for value in (duration, fps, width, height, frames)
    ):
        raise ValueError(f"invalid media properties for {source}")
    return VideoProbe(
        width=width,
        height=height,
        fps=fps,
        num_frames=frames,
        duration_seconds=duration,
        codec_name=str(video.get("codec_name") or ""),
        pixel_format=str(video.get("pix_fmt") or ""),
        color_range=str(video.get("color_range") or "unknown"),
        video_streams=1,
        audio_streams=sum(stream.get("codec_type") == "audio" for stream in streams),
        data_streams=sum(stream.get("codec_type") == "data" for stream in streams),
    )


class VideoResolver:
    """Resolve explicitly staged source videos recursively by EPIC video ID."""

    def __init__(
        self,
        raw_root: str | Path,
        *,
        source_objects: dict[str, SourceObject],
    ):
        self.raw_root = Path(raw_root).resolve()
        if not self.raw_root.is_dir():
            raise ValueError(f"Raw root does not exist: {self.raw_root}")
        if not source_objects:
            raise ValueError("formal source inventory contains no source objects")
        self._source_objects = dict(source_objects)
        self._verified: dict[str, Path] = {}

    @staticmethod
    def _sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(chunk_size):
                digest.update(chunk)
        return digest.hexdigest()

    def resolve(self, video_id: str) -> Path:
        if not video_id or Path(video_id).name != video_id:
            raise ValueError(f"unsafe video_id {video_id!r}")
        if video_id in self._verified:
            return self._verified[video_id]
        record = self._source_objects.get(video_id)
        if record is None:
            raise FileNotFoundError(f"source inventory does not cover {video_id}")
        source = (self.raw_root / record.relative_path).resolve()
        try:
            source.relative_to(self.raw_root)
        except ValueError as error:
            raise ValueError("source path escapes Raw root") from error
        if (
            not source.is_file()
            or source.is_symlink()
            or source.stat().st_size != record.size_bytes
            or self._sha256(source) != record.sha256
        ):
            raise ValueError(f"local source bytes do not match inventory: {video_id}")
        self._verified[video_id] = source
        return source

    def record(self, video_id: str) -> SourceObject:
        record = self._source_objects.get(video_id)
        if record is None:
            raise FileNotFoundError(f"source inventory does not cover {video_id}")
        return record


def encode_clip(
    source: str | Path,
    destination: str | Path,
    *,
    start_seconds: float,
    stop_seconds: float,
    exact_frame_count: int | None = None,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> VideoProbe:
    config.validate()
    source_path = Path(source)
    destination_path = Path(destination)
    duration = stop_seconds - start_seconds
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise ValueError("clip start must be finite and non-negative")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("clip duration must be finite and positive")
    if destination_path.exists():
        raise FileExistsError(f"refusing to overwrite encoded clip {destination_path}")
    filter_graph = (
        f"fps=fps={config.output_fps}:start_time=0:round=near,"
        f"scale={config.output_size}:{config.output_size}:"
        "force_original_aspect_ratio=decrease:force_divisible_by=2:out_range=tv,"
        f"pad={config.output_size}:{config.output_size}:(ow-iw)/2:(oh-ih)/2,"
        "format=yuv420p,setparams=range=limited"
    )
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_seconds:.6f}",
        "-i",
        str(source_path),
        "-t",
        f"{duration:.6f}",
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-write_tmcd",
        "0",
        "-vf",
        filter_graph,
        "-c:v",
        config.video_codec,
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        config.video_pixel_format,
        "-threads",
        str(config.video_threads),
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
    ]
    if exact_frame_count is not None:
        if exact_frame_count <= 0:
            raise ValueError("exact_frame_count must be positive")
        command.extend(["-frames:v", str(exact_frame_count)])
    command.append(str(destination_path))
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if (
        result.returncode != 0
        or not destination_path.is_file()
        or destination_path.stat().st_size <= 0
    ):
        raise ValueError(
            f"ffmpeg failed for {source_path}: "
            f"{result.stderr.strip() or destination_path}"
        )
    probe = probe_video(destination_path)
    if (
        probe.video_streams != 1
        or probe.audio_streams != 0
        or probe.data_streams != 0
        or probe.codec_name != "h264"
        or probe.pixel_format != config.video_pixel_format
        or probe.color_range not in {"tv", "unknown"}
        or (probe.width, probe.height) != (config.output_size, config.output_size)
        or abs(probe.fps - config.output_fps) > 0.01
    ):
        raise ValueError(f"encoded clip violates the frozen media contract: {probe}")
    if exact_frame_count is not None and probe.num_frames != exact_frame_count:
        raise ValueError(
            f"encoded clip has {probe.num_frames} frames, expected {exact_frame_count}"
        )
    return probe


def _text_size(
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont, text: str
) -> tuple[int, int]:
    left, top, right, bottom = font.getbbox(text)
    return right - left, bottom - top


def _wrap_text(
    text: str,
    *,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    maximum_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        raise ValueError("action-card text is empty")
    lines: list[str] = []
    current = ""
    for word in words:
        proposal = word if not current else f"{current} {word}"
        if _text_size(font, proposal)[0] <= maximum_width:
            current = proposal
            continue
        if current:
            lines.append(current)
            current = ""
        if _text_size(font, word)[0] <= maximum_width:
            current = word
            continue
        chunk = ""
        for character in word:
            proposal = chunk + character
            if chunk and _text_size(font, proposal)[0] > maximum_width:
                lines.append(chunk)
                chunk = character
            else:
                chunk = proposal
        current = chunk
    if current:
        lines.append(current)
    return lines


def action_card_spec(
    action_text: str,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Return the deterministic 512-square layout used by the overlay renderer."""
    config.validate()
    normalized = " ".join(action_text.split())
    if not normalized or any(ord(character) < 32 for character in normalized):
        raise ValueError("action-card text must be printable and non-empty")
    maximum_text_width = config.card_max_width - 2 * config.card_horizontal_padding
    title_size = config.card_title_font_size
    title_font = ImageFont.load_default(size=title_size)
    title_line_height = sum(title_font.getmetrics())
    action_size = config.card_action_font_size
    action_font = ImageFont.load_default(size=action_size)
    lines = _wrap_text(
        normalized,
        font=action_font,
        maximum_width=maximum_text_width,
    )
    if len(lines) > 4:
        raise ValueError("action-card text exceeds the fixed four-line layout")
    title_width = _text_size(title_font, config.card_title)[0]
    action_width = max(_text_size(action_font, line)[0] for line in lines)
    content_width = max(title_width, action_width)
    width = content_width + 2 * config.card_horizontal_padding
    if width > config.card_max_width:
        raise ValueError("action-card text exceeds the maximum card width")
    x0 = config.output_size - width - 28
    line_height = config.card_action_line_height
    height = 18 + title_line_height + 8 + line_height * len(lines) + 18
    if height > 240:
        raise ValueError("action-card text does not fit the fixed-size layout")
    y0 = config.output_size - height - 28
    x1, y1 = x0 + width, y0 + height
    return {
        "title": config.card_title,
        "action_text": normalized,
        "action_lines": lines,
        "width_policy": "fit-content",
        "content_width": content_width,
        "horizontal_padding": config.card_horizontal_padding,
        "maximum_width": config.card_max_width,
        "card_bbox": [x0, y0, x1, y1],
        "shadow_bbox": [
            max(0, x0 - 16),
            max(0, y0 - 12),
            min(config.output_size, x1 + 22),
            min(config.output_size, y1 + 28),
        ],
        "title_font_size": title_size,
        "action_font_size": action_size,
        "line_height": line_height,
        "font_source": "Pillow embedded default",
        "card_radius": 22,
        "card_rgba": [255, 255, 255, 250],
        "border_rgba": [255, 255, 255, 210],
        "title_rgba": [67, 72, 80, 255],
        "action_rgba": [20, 128, 226, 255],
        "animation": {
            "name": "fade-float-dwell-fade",
            "entrance_frames": config.card_entrance_frames,
            "dwell_frames": config.card_dwell_frames,
            "exit_frames": config.card_exit_frames,
            "float_up_pixels": config.card_float_pixels,
            "entrance_easing": "ease-out-cubic",
            "opacity_easing": "smoothstep",
        },
    }


def _action_card_image(
    action_text: str,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[Image.Image, dict[str, Any]]:
    spec = action_card_spec(action_text, config=config)
    canvas = Image.new("RGBA", (config.output_size, config.output_size), (0, 0, 0, 0))
    x0, y0, x1, y1 = spec["card_bbox"]
    shadow_mask = Image.new("L", canvas.size, 0)
    shadow_draw = ImageDraw.Draw(shadow_mask)
    shadow_draw.rounded_rectangle(
        (x0 + 4, y0 + 8, x1 + 4, y1 + 8),
        radius=spec["card_radius"],
        fill=82,
    )
    shadow_mask = shadow_mask.filter(ImageFilter.GaussianBlur(radius=10))
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow.putalpha(shadow_mask)
    canvas.alpha_composite(shadow)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        tuple(spec["card_bbox"]),
        radius=spec["card_radius"],
        fill=tuple(spec["card_rgba"]),
        outline=tuple(spec["border_rgba"]),
        width=1,
    )
    title_font = ImageFont.load_default(size=spec["title_font_size"])
    action_font = ImageFont.load_default(size=spec["action_font_size"])
    title_left, title_top, _, _ = title_font.getbbox(spec["title"])
    draw.text(
        (x0 + spec["horizontal_padding"] - title_left, y0 + 18 - title_top),
        spec["title"],
        font=title_font,
        fill=tuple(spec["title_rgba"]),
    )
    text_y = y0 + 18 + sum(title_font.getmetrics()) + 8
    for line in spec["action_lines"]:
        left, top, _, _ = action_font.getbbox(line)
        draw.text(
            (x0 + spec["horizontal_padding"] - left, text_y - top),
            line,
            font=action_font,
            fill=tuple(spec["action_rgba"]),
        )
        text_y += spec["line_height"]
    return canvas, spec


def render_action_card_overlay(
    action_text: str,
    destination: str | Path,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    canvas, spec = _action_card_image(action_text, config=config)
    output = Path(destination)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite action-card overlay {output}")
    canvas.save(output, format="PNG", optimize=False, compress_level=9)
    return spec


def _composite_action_card(
    frame: bytes,
    action_text: str,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[bytes, dict[str, Any]]:
    expected = config.output_size * config.output_size * 3
    if len(frame) != expected:
        raise ValueError("decoded RGB frame has unexpected byte length")
    base = Image.frombytes(
        "RGB",
        (config.output_size, config.output_size),
        frame,
    ).convert("RGBA")
    card, spec = _action_card_image(action_text, config=config)
    return Image.alpha_composite(base, card).convert("RGB").tobytes(), spec


def action_card_animation_state(
    hold_offset: int,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, float | int | str]:
    """Return the deterministic opacity/position state for one hold frame."""
    config.validate()
    if hold_offset < 0 or hold_offset >= config.freeze_frames:
        raise ValueError("card animation offset is outside the frozen hold")
    entrance_stop = config.card_entrance_frames
    dwell_stop = entrance_stop + config.card_dwell_frames
    if hold_offset < entrance_stop:
        denominator = max(1, config.card_entrance_frames - 1)
        progress = hold_offset / denominator
        opacity = progress * progress * (3.0 - 2.0 * progress)
        motion = 1.0 - (1.0 - progress) ** 3
        translate_y = round(config.card_float_pixels * (1.0 - motion))
        phase = "entrance"
    elif hold_offset < dwell_stop:
        progress = 1.0
        opacity = 1.0
        translate_y = 0
        phase = "dwell"
    else:
        denominator = max(1, config.card_exit_frames - 1)
        progress = (hold_offset - dwell_stop) / denominator
        opacity = 1.0 - progress * progress * (3.0 - 2.0 * progress)
        translate_y = 0
        phase = "exit"
    return {
        "phase": phase,
        "phase_progress": progress,
        "opacity": opacity,
        "translate_y": translate_y,
    }


def _animated_action_card_frames(
    frame: bytes,
    action_text: str,
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[tuple[bytes, ...], dict[str, Any]]:
    """Render all 32 deterministic fade/float frames over one frozen frame."""
    expected = config.output_size * config.output_size * 3
    if len(frame) != expected:
        raise ValueError("decoded RGB frame has unexpected byte length")
    base = Image.frombytes(
        "RGB",
        (config.output_size, config.output_size),
        frame,
    ).convert("RGBA")
    card, spec = _action_card_image(action_text, config=config)
    cache: dict[tuple[float, int], bytes] = {(0.0, 0): frame}
    rendered: list[bytes] = []
    for hold_offset in range(config.freeze_frames):
        state = action_card_animation_state(hold_offset, config=config)
        opacity = float(state["opacity"])
        translate_y = int(state["translate_y"])
        if opacity <= 0.0:
            rendered.append(frame)
            continue
        cache_key = (round(opacity, 12), translate_y)
        cached = cache.get(cache_key)
        if cached is not None:
            rendered.append(cached)
            continue
        layer = Image.new("RGBA", card.size, (0, 0, 0, 0))
        layer.alpha_composite(card, dest=(0, translate_y))
        if opacity < 1.0:
            alpha = layer.getchannel("A").point(
                [round(value * opacity) for value in range(256)]
            )
            layer.putalpha(alpha)
        composite = Image.alpha_composite(base, layer).convert("RGB").tobytes()
        cache[cache_key] = composite
        rendered.append(composite)
    if len(rendered) != config.freeze_frames:
        raise RuntimeError("card animation did not render the complete hold")
    return tuple(rendered), spec


def build_overlay_events(
    action_clips: tuple[ActionClip, ...],
    *,
    input_frames: int,
    window_start_seconds: float,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[OverlayEvent, ...]:
    if input_frames <= 0:
        raise ValueError("Input must contain at least one frame")
    if len(action_clips) != 1:
        raise ValueError("Task 282 requires exactly one action clip per sample")
    if window_start_seconds < 0:
        raise ValueError("source window starts before the original video")
    events: list[OverlayEvent] = []
    previous_key: tuple[float, str] | None = None
    for event_index, clip in enumerate(action_clips):
        key = (clip.start_seconds, clip.narration_id)
        if previous_key is not None and key < previous_key:
            raise ValueError("action clips are not in canonical chronological order")
        previous_key = key
        relative_start_seconds = clip.start_seconds - window_start_seconds
        relative_stop_seconds = clip.stop_seconds - window_start_seconds
        if relative_start_seconds < 0 or relative_stop_seconds <= 0:
            raise ValueError("source window excludes the labelled action clip")
        input_start = min(
            input_frames - 1,
            max(
                0,
                math.floor(relative_start_seconds * config.output_fps + 0.5),
            ),
        )
        input_stop = min(
            input_frames - 1,
            max(
                input_start,
                math.ceil(relative_stop_seconds * config.output_fps) - 1,
            ),
        )
        target_freeze_start = input_start + event_index * config.freeze_frames
        events.append(
            OverlayEvent(
                event_index=event_index,
                narration_id=clip.narration_id,
                action_text=clip.narration,
                input_start_frame=input_start,
                input_stop_frame=input_stop,
                target_freeze_start_frame=target_freeze_start,
                target_freeze_stop_frame=(
                    target_freeze_start + config.freeze_frames - 1
                ),
                target_resume_frame=target_freeze_start + config.freeze_frames,
            )
        )
    return tuple(events)


def encode_overlay_target(
    input_video: str | Path,
    destination: str | Path,
    *,
    action_clips: tuple[ActionClip, ...],
    window_start_seconds: float,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[VideoProbe, tuple[OverlayEvent, ...]]:
    """Insert one card-bearing hold at the action start in a source window."""
    config.validate()
    source = Path(input_video)
    output = Path(destination)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite overlay target {output}")
    input_probe = probe_video(source)
    events = build_overlay_events(
        action_clips,
        input_frames=input_probe.num_frames,
        window_start_seconds=window_start_seconds,
        config=config,
    )
    expected_frames = input_probe.num_frames + len(events) * config.freeze_frames
    events_by_frame: dict[int, list[OverlayEvent]] = {}
    for event in events:
        events_by_frame.setdefault(event.input_start_frame, []).append(event)

    decoder = _raw_decode_process(source)
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{config.output_size}x{config.output_size}",
        "-framerate",
        str(config.output_fps),
        "-i",
        "-",
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-frames:v",
        str(expected_frames),
        "-c:v",
        config.video_codec,
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        config.video_pixel_format,
        "-threads",
        str(config.video_threads),
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        str(output),
    ]
    encoder = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    frame_bytes = config.output_size * config.output_size * 3
    if decoder.stdout is None or encoder.stdin is None:
        raise RuntimeError("video stream pipes were not created")
    try:
        for frame_index in range(input_probe.num_frames):
            frame = _read_exact(decoder.stdout, frame_bytes)
            if len(frame) != frame_bytes:
                raise ValueError(f"Input decode ended before frame {frame_index}")
            for event in events_by_frame.get(frame_index, []):
                animated_frames, _ = _animated_action_card_frames(
                    frame,
                    event.action_text,
                    config=config,
                )
                for animated_frame in animated_frames:
                    encoder.stdin.write(animated_frame)
            encoder.stdin.write(frame)
        if decoder.stdout.read(1):
            raise ValueError("Input decode contains unexpected extra frames")
    except (BrokenPipeError, OSError, ValueError):
        decoder.terminate()
        encoder.terminate()
        raise
    finally:
        decoder.stdout.close()
        encoder.stdin.close()
    decoder_stderr = (
        decoder.stderr.read().decode("utf-8", errors="replace")
        if decoder.stderr
        else ""
    )
    encoder_stderr = (
        encoder.stderr.read().decode("utf-8", errors="replace")
        if encoder.stderr
        else ""
    )
    decoder_return = decoder.wait()
    encoder_return = encoder.wait()
    if decoder_return or encoder_return:
        raise ValueError(
            "ffmpeg multi-action render failed: "
            f"decode={decoder_stderr.strip()} encode={encoder_stderr.strip()}"
        )
    if not output.is_file() or output.stat().st_size <= 0:
        raise ValueError("ffmpeg multi-action render produced no Target")
    probe = probe_video(output)
    if probe.num_frames != expected_frames:
        raise ValueError(
            f"overlay target has {probe.num_frames} frames, expected {expected_frames}"
        )
    return probe, events


def decode_rgb_frame(path: str | Path, frame_index: int) -> np.ndarray:
    if frame_index < 0:
        raise ValueError("frame index must be non-negative")
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            f"select=eq(n\\,{frame_index})",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=False,
        capture_output=True,
    )
    expected = DEFAULT_CONFIG.output_size * DEFAULT_CONFIG.output_size * 3
    if result.returncode != 0 or len(result.stdout) != expected:
        raise ValueError(f"failed to decode frame {frame_index} from {path}")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        DEFAULT_CONFIG.output_size,
        DEFAULT_CONFIG.output_size,
        3,
    )


def _difference_metrics(left: np.ndarray, right: np.ndarray) -> dict[str, float | int]:
    difference = np.abs(left.astype(np.int16) - right.astype(np.int16))
    return {
        "mean_abs_rgb": float(difference.mean()),
        "p99_abs_rgb": float(np.percentile(difference, 99)),
        "max_abs_rgb": int(difference.max()),
    }


def _validate_animation_frame_metrics(
    expected_animation: dict[str, float | int],
    outside_card: dict[str, float | int],
    *,
    narration_id: str,
    hold_offset: int,
) -> None:
    """Apply codec-aware bounds without weakening spatial/timeline checks."""
    if (
        expected_animation["mean_abs_rgb"] > 3.0
        or expected_animation["p99_abs_rgb"] > ANIMATION_P99_ABS_RGB_LIMIT
        or outside_card["mean_abs_rgb"] > 3.0
    ):
        raise ValueError(
            "animated action card relationship failed for "
            f"{narration_id} at offset {hold_offset}"
        )


def _raw_decode_process(
    path: str | Path,
    *,
    first_frame: int = 0,
) -> subprocess.Popen[bytes]:
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
    ]
    if first_frame:
        command.extend(["-vf", f"select=gte(n\\,{first_frame})"])
    command.extend(
        [
            # Ubuntu 22.04 ships FFmpeg 4.4, which predates the output-side
            # -fps_mode option.  -vsync 0 is its compatible passthrough form
            # and preserves the same one-decoded-frame/one-raw-frame contract.
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _read_exact(stream: Any, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def audit_overlay_relationship(
    input_video: str | Path,
    target_video: str | Path,
    *,
    action_clips: tuple[ActionClip, ...],
    window_start_seconds: float,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    """Prove the inserted hold and every replayed source-window frame."""
    input_probe = probe_video(input_video)
    target_probe = probe_video(target_video)
    events = build_overlay_events(
        action_clips,
        input_frames=input_probe.num_frames,
        window_start_seconds=window_start_seconds,
        config=config,
    )
    expected_target_frames = input_probe.num_frames + len(events) * config.freeze_frames
    if target_probe.num_frames != expected_target_frames:
        raise ValueError(
            "Target frame count is not Input plus every frozen hold interval"
        )
    events_by_frame: dict[int, list[OverlayEvent]] = {}
    for event in events:
        events_by_frame.setdefault(event.input_start_frame, []).append(event)

    input_process = _raw_decode_process(input_video)
    target_process = _raw_decode_process(target_video)
    if input_process.stdout is None or target_process.stdout is None:
        raise RuntimeError("raw decoder pipes were not created")
    frame_bytes = config.output_size * config.output_size * 3
    replay_histogram = np.zeros(256, dtype=np.int64)
    replay_absolute_sum = 0
    replay_maximum = 0
    replay_max_frame_mean = 0.0
    replay_max_frame_p99 = 0.0
    maximum_expected_animation_mean = 0.0
    maximum_expected_animation_p99 = 0.0
    maximum_outside_card_mean = 0.0
    minimum_full_visibility_inside_card_mean = math.inf
    maximum_dwell_stability_mean = 0.0
    target_cursor = 0
    try:
        for input_frame_index in range(input_probe.num_frames):
            input_bytes = _read_exact(input_process.stdout, frame_bytes)
            if len(input_bytes) != frame_bytes:
                raise ValueError(f"Input decode ended before frame {input_frame_index}")
            input_frame = np.frombuffer(input_bytes, dtype=np.uint8).reshape(
                config.output_size,
                config.output_size,
                3,
            )
            for event in events_by_frame.get(input_frame_index, []):
                if event.target_freeze_start_frame != target_cursor:
                    raise ValueError(
                        "overlay event schedule does not match Target cursor"
                    )
                expected_frames, spec = _animated_action_card_frames(
                    input_bytes,
                    event.action_text,
                    config=config,
                )
                card_x0, card_y0, card_x1, card_y1 = spec["card_bbox"]
                shadow_x0, shadow_y0, shadow_x1, shadow_y1 = spec["shadow_bbox"]
                x0, y0 = min(card_x0, shadow_x0), min(card_y0, shadow_y0)
                x1 = max(card_x1, shadow_x1)
                y1 = min(
                    config.output_size,
                    max(card_y1, shadow_y1) + config.card_float_pixels,
                )
                support = np.zeros(input_frame.shape[:2], dtype=np.bool_)
                support[
                    max(0, y0) : min(config.output_size, y1),
                    max(0, x0) : min(config.output_size, x1),
                ] = True
                dwell_first: np.ndarray | None = None
                for hold_offset in range(config.freeze_frames):
                    freeze_bytes = _read_exact(target_process.stdout, frame_bytes)
                    if len(freeze_bytes) != frame_bytes:
                        raise ValueError(
                            "Target ended inside hold for "
                            f"{event.narration_id} at offset {hold_offset}"
                        )
                    freeze_frame = np.frombuffer(
                        freeze_bytes,
                        dtype=np.uint8,
                    ).reshape(config.output_size, config.output_size, 3)
                    expected_frame = np.frombuffer(
                        expected_frames[hold_offset],
                        dtype=np.uint8,
                    ).reshape(config.output_size, config.output_size, 3)
                    expected_animation = _difference_metrics(
                        freeze_frame,
                        expected_frame,
                    )
                    outside = _difference_metrics(
                        freeze_frame[~support],
                        input_frame[~support],
                    )
                    maximum_expected_animation_mean = max(
                        maximum_expected_animation_mean,
                        float(expected_animation["mean_abs_rgb"]),
                    )
                    maximum_expected_animation_p99 = max(
                        maximum_expected_animation_p99,
                        float(expected_animation["p99_abs_rgb"]),
                    )
                    maximum_outside_card_mean = max(
                        maximum_outside_card_mean,
                        float(outside["mean_abs_rgb"]),
                    )
                    state = action_card_animation_state(
                        hold_offset,
                        config=config,
                    )
                    if state["phase"] == "dwell":
                        inside = _difference_metrics(
                            freeze_frame[card_y0:card_y1, card_x0:card_x1],
                            input_frame[card_y0:card_y1, card_x0:card_x1],
                        )
                        minimum_full_visibility_inside_card_mean = min(
                            minimum_full_visibility_inside_card_mean,
                            float(inside["mean_abs_rgb"]),
                        )
                        if dwell_first is None:
                            dwell_first = freeze_frame.copy()
                        else:
                            stability = _difference_metrics(dwell_first, freeze_frame)
                            maximum_dwell_stability_mean = max(
                                maximum_dwell_stability_mean,
                                float(stability["mean_abs_rgb"]),
                            )
                    _validate_animation_frame_metrics(
                        expected_animation,
                        outside,
                        narration_id=event.narration_id,
                        hold_offset=hold_offset,
                    )
                    target_cursor += 1
                if dwell_first is None:
                    raise ValueError("animated hold contains no full-visibility frame")
            replay_bytes = _read_exact(target_process.stdout, frame_bytes)
            if len(replay_bytes) != frame_bytes:
                raise ValueError(
                    f"Target replay ended before Input frame {input_frame_index}"
                )
            replay = np.frombuffer(replay_bytes, dtype=np.uint8)
            source = np.frombuffer(input_bytes, dtype=np.uint8)
            difference = np.abs(source.astype(np.int16) - replay.astype(np.int16))
            frame_mean = float(difference.mean())
            frame_p99 = float(np.percentile(difference, 99))
            replay_max_frame_mean = max(replay_max_frame_mean, frame_mean)
            replay_max_frame_p99 = max(replay_max_frame_p99, frame_p99)
            replay_absolute_sum += int(difference.sum(dtype=np.int64))
            replay_maximum = max(replay_maximum, int(difference.max()))
            replay_histogram += np.bincount(difference.ravel(), minlength=256)
            target_cursor += 1
        if input_process.stdout.read(1) or target_process.stdout.read(1):
            raise ValueError("Input or Target decode contains unexpected extra frames")
    finally:
        input_process.stdout.close()
        target_process.stdout.close()
    input_stderr = (
        input_process.stderr.read().decode("utf-8", errors="replace")
        if input_process.stderr
        else ""
    )
    target_stderr = (
        target_process.stderr.read().decode("utf-8", errors="replace")
        if target_process.stderr
        else ""
    )
    input_return = input_process.wait()
    target_return = target_process.wait()
    if input_return or target_return:
        raise ValueError(
            "decoded timeline comparison failed: "
            f"input={input_stderr.strip()} target={target_stderr.strip()}"
        )
    if target_cursor != expected_target_frames:
        raise ValueError(
            "decoded Target cursor does not reach the expected final frame"
        )
    replay_values = int(replay_histogram.sum())
    expected_replay_values = input_probe.num_frames * frame_bytes
    if replay_values != expected_replay_values:
        raise ValueError("complete replay comparison pixel count mismatch")
    replay_p99_rank = max(1, math.ceil(replay_values * 0.99))
    replay_p99 = int(np.searchsorted(np.cumsum(replay_histogram), replay_p99_rank))
    replay_mean = replay_absolute_sum / replay_values
    if (
        replay_mean > 3.0
        or replay_p99 > 12
        or replay_max_frame_mean > 5.0
        or replay_max_frame_p99 > 25.0
    ):
        raise ValueError("Target does not faithfully replay the complete Input")
    if maximum_dwell_stability_mean > 1.5:
        raise ValueError("at least one animated card dwell is unstable")
    if (
        not math.isfinite(minimum_full_visibility_inside_card_mean)
        or minimum_full_visibility_inside_card_mean < 1.0
    ):
        raise ValueError("at least one animated card is not visibly present")
    return {
        "event_count": len(events),
        "freeze_frames": config.freeze_frames,
        "freeze_seconds": config.freeze_seconds,
        "checked_frozen_frames": len(events) * config.freeze_frames,
        "animation": {
            "name": "fade-float-dwell-fade",
            "entrance_frames": config.card_entrance_frames,
            "dwell_frames": config.card_dwell_frames,
            "exit_frames": config.card_exit_frames,
            "float_up_pixels": config.card_float_pixels,
        },
        "animated_card_frames_checked": len(events) * config.freeze_frames,
        "maximum_expected_animation_mean_abs_rgb": maximum_expected_animation_mean,
        "maximum_expected_animation_p99_abs_rgb": maximum_expected_animation_p99,
        "maximum_outside_card_mean_abs_rgb": maximum_outside_card_mean,
        "minimum_full_visibility_inside_card_mean_abs_rgb": (
            minimum_full_visibility_inside_card_mean
        ),
        "maximum_dwell_stability_mean_abs_rgb": maximum_dwell_stability_mean,
        "complete_input_window_replay": {
            "compared_frames": input_probe.num_frames,
            "compared_rgb_values": replay_values,
            "mean_abs_rgb": replay_mean,
            "p99_abs_rgb": replay_p99,
            "max_abs_rgb": replay_maximum,
            "maximum_frame_mean_abs_rgb": replay_max_frame_mean,
            "maximum_frame_p99_abs_rgb": replay_max_frame_p99,
        },
        "valid": True,
    }
