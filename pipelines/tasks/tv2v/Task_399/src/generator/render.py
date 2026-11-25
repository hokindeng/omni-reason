"""Deterministic procedural scene, transition, and annotation renderer."""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Iterable
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL import __version__ as pillow_version

from .config import FPS, HEIGHT, NUM_FRAMES, WIDTH, CandidateConfig, SceneConfig, TransitionEvent

_FONT_SMALL = ImageFont.load_default(size=13)
_FONT_BODY = ImageFont.load_default(size=16)
_FONT_HEADLINE = ImageFont.load_default(size=18)
_FONT_SCENE = ImageFont.load_default(size=26)


def encoder_identity() -> str:
    version = getattr(imageio_ffmpeg, "__version__", "unknown")
    if version != "0.6.0":
        raise RuntimeError(f"imageio-ffmpeg version drift: expected 0.6.0, observed {version}")
    if pillow_version != "12.0.0":
        raise RuntimeError(f"Pillow version drift: expected 12.0.0, observed {pillow_version}")
    executable = Path(imageio_ffmpeg.get_ffmpeg_exe())
    digest = hashlib.sha256(executable.read_bytes()).hexdigest()
    font_digest = hashlib.sha256(_FONT_HEADLINE.font_bytes).hexdigest()
    result = subprocess.run(
        [str(executable), "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    first_line = result.stdout.splitlines()[0].strip()
    return (
        f"numpy/{np.__version__};Pillow/{pillow_version};font-sha256={font_digest};"
        f"imageio-ffmpeg/{version};{first_line};binary-sha256={digest}"
    )


def _rgb_blend(left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
    bounded = min(1.0, max(0.0, float(alpha)))
    mixed = left.astype(np.float32) * (1.0 - bounded) + right.astype(np.float32) * bounded
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def _render_scene(scene: SceneConfig, frame_index: int) -> np.ndarray:
    y_alpha = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None, None]
    start = np.asarray(scene.background_start_rgb, dtype=np.float32)[None, None, :]
    end = np.asarray(scene.background_end_rgb, dtype=np.float32)[None, None, :]
    row = start * (1.0 - y_alpha) + end * y_alpha
    image = Image.fromarray(np.repeat(row, WIDTH, axis=1).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image)

    grid_color = tuple(int(value * 0.45) for value in scene.accent_rgb)
    offset_x = (frame_index * abs(scene.motion_dx)) % scene.grid_spacing
    offset_y = (frame_index * abs(scene.motion_dy)) % scene.grid_spacing
    for x in range(-scene.grid_spacing + offset_x, WIDTH, scene.grid_spacing):
        draw.line((x, 0, x, HEIGHT - 1), fill=grid_color, width=1)
    for y in range(-scene.grid_spacing + offset_y, HEIGHT, scene.grid_spacing):
        draw.line((0, y, WIDTH - 1, y), fill=grid_color, width=1)

    phase = frame_index + scene.shape_phase
    circle_x = 68 + (phase * abs(scene.motion_dx) * 3) % (WIDTH - 136)
    circle_y = 58 + (phase * abs(scene.motion_dy) * 2) % (HEIGHT - 116)
    draw.ellipse(
        (circle_x - 31, circle_y - 31, circle_x + 31, circle_y + 31),
        outline=(245, 245, 245),
        width=3,
    )
    draw.ellipse(
        (circle_x - 27, circle_y - 27, circle_x + 27, circle_y + 27),
        fill=scene.accent_rgb,
    )

    box_x = WIDTH - 84 - (phase * (abs(scene.motion_dx) + 2)) % (WIDTH - 168)
    box_y = 42 + (phase * (abs(scene.motion_dy) + 1)) % (HEIGHT - 112)
    draw.rectangle((box_x - 34, box_y - 26, box_x + 34, box_y + 26), fill=(20, 20, 20))
    draw.rectangle(
        (box_x - 30, box_y - 22, box_x + 30, box_y + 22),
        fill=scene.secondary_rgb,
    )

    triangle_y = 182 + int(16 * np.sin(phase * 0.13))
    points = [
        (WIDTH // 2, triangle_y - 30),
        (WIDTH // 2 - 34, triangle_y + 26),
        (WIDTH // 2 + 34, triangle_y + 26),
    ]
    draw.polygon(points, fill=(245, 245, 245), outline=scene.accent_rgb)
    draw.line(points + [points[0]], fill=scene.accent_rgb, width=3, joint="curve")

    scene_number = int(scene.scene_id.split("-")[-1]) + 1
    draw.text(
        (18, HEIGHT - 48),
        f"SCENE {scene_number}",
        font=_FONT_SCENE,
        fill=(250, 250, 250),
        stroke_width=3,
        stroke_fill=(10, 10, 10),
    )
    return np.asarray(image, dtype=np.uint8)


def _render_state(config: CandidateConfig, state: str, frame_index: int) -> np.ndarray:
    if state == "black":
        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    if state == "white":
        return np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    if not state.startswith("scene-"):
        raise ValueError(f"unsupported render state: {state}")
    return _render_scene(config.scenes[int(state.split("-")[-1])], frame_index)


def _resize_about_center(frame: np.ndarray, scale: float, background: np.ndarray) -> np.ndarray:
    scale = max(0.08, float(scale))
    if abs(scale - 1.0) < 1e-9:
        return frame.copy()
    image = Image.fromarray(frame, mode="RGB")
    if scale < 1.0:
        new_width = max(2, int(round(WIDTH * scale)))
        new_height = max(2, int(round(HEIGHT * scale)))
        resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
        result = Image.fromarray(background.copy(), mode="RGB")
        result.paste(resized, ((WIDTH - new_width) // 2, (HEIGHT - new_height) // 2))
        return np.asarray(result, dtype=np.uint8)
    crop_width = max(2, int(round(WIDTH / scale)))
    crop_height = max(2, int(round(HEIGHT / scale)))
    x0 = (WIDTH - crop_width) // 2
    y0 = (HEIGHT - crop_height) // 2
    crop = image.crop((x0, y0, x0 + crop_width, y0 + crop_height))
    return np.asarray(crop.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR), dtype=np.uint8)


def _transition_frame(
    outgoing: np.ndarray,
    incoming: np.ndarray,
    event: TransitionEvent,
    frame_index: int,
) -> np.ndarray:
    progress = (
        1.0
        if event.duration_frames == 1
        else (frame_index - event.start_frame) / (event.duration_frames - 1)
    )
    progress = min(1.0, max(0.0, progress))
    kind = event.transition_type

    if kind == "hard_cut":
        return incoming.copy()
    if kind in {"cross_dissolve", "fade_in_from_black", "fade_out_to_black"}:
        return _rgb_blend(outgoing, incoming, progress)
    if kind in {"dip_to_black", "dip_to_white"}:
        color = np.zeros_like(outgoing) if kind == "dip_to_black" else np.full_like(outgoing, 255)
        if progress <= 0.5:
            return _rgb_blend(outgoing, color, progress * 2.0)
        return _rgb_blend(color, incoming, (progress - 0.5) * 2.0)
    if kind.startswith("wipe_"):
        result = outgoing.copy()
        if kind == "wipe_left":
            boundary = int(round(WIDTH * (1.0 - progress)))
            result[:, boundary:] = incoming[:, boundary:]
        elif kind == "wipe_right":
            boundary = int(round(WIDTH * progress))
            result[:, :boundary] = incoming[:, :boundary]
        elif kind == "wipe_up":
            boundary = int(round(HEIGHT * (1.0 - progress)))
            result[boundary:, :] = incoming[boundary:, :]
        elif kind == "wipe_down":
            boundary = int(round(HEIGHT * progress))
            result[:boundary, :] = incoming[:boundary, :]
        return result
    if kind.startswith("slide_"):
        result = outgoing.copy()
        visible = int(round(WIDTH * progress))
        if kind == "slide_left" and visible:
            result[:, WIDTH - visible :] = incoming[:, :visible]
        elif kind == "slide_right" and visible:
            result[:, :visible] = incoming[:, WIDTH - visible :]
        return result
    if kind.startswith("push_"):
        result = np.zeros_like(outgoing)
        shift = int(round(WIDTH * progress))
        if kind == "push_left":
            if shift < WIDTH:
                result[:, : WIDTH - shift] = outgoing[:, shift:]
            if shift:
                result[:, WIDTH - shift :] = incoming[:, :shift]
        else:
            if shift < WIDTH:
                result[:, shift:] = outgoing[:, : WIDTH - shift]
            if shift:
                result[:, :shift] = incoming[:, WIDTH - shift :]
        return result
    if kind in {"iris_open", "iris_close"}:
        yy, xx = np.ogrid[:HEIGHT, :WIDTH]
        distance = np.sqrt((xx - WIDTH / 2.0) ** 2 + (yy - HEIGHT / 2.0) ** 2)
        maximum = float(np.sqrt((WIDTH / 2.0) ** 2 + (HEIGHT / 2.0) ** 2))
        mask = (
            distance <= maximum * progress
            if kind == "iris_open"
            else distance >= maximum * (1.0 - progress)
        )
        result = outgoing.copy()
        result[mask] = incoming[mask]
        return result
    if kind == "zoom_in_transition":
        zoomed = _resize_about_center(incoming, 0.35 + 0.65 * progress, outgoing)
        return _rgb_blend(outgoing, zoomed, progress)
    if kind == "zoom_out_transition":
        zoomed = _resize_about_center(outgoing, 1.0 - 0.65 * progress, incoming)
        return _rgb_blend(zoomed, incoming, progress)
    raise ValueError(f"unsupported transition type: {kind}")


def render_clean_frame(config: CandidateConfig, frame_index: int) -> np.ndarray:
    if not 0 <= frame_index < NUM_FRAMES:
        raise ValueError("frame_index outside media timeline")
    current_state = config.transitions[0].from_state
    for event in config.transitions:
        if frame_index < event.start_frame:
            return _render_state(config, current_state, frame_index)
        if event.start_frame <= frame_index <= event.end_frame:
            outgoing = _render_state(config, event.from_state, frame_index)
            incoming = _render_state(config, event.to_state, frame_index)
            return _transition_frame(outgoing, incoming, event, frame_index)
        current_state = event.to_state
    return _render_state(config, current_state, frame_index)


def active_annotation_event(config: CandidateConfig, frame_index: int) -> TransitionEvent | None:
    matches = [
        event
        for event in config.transitions
        if event.display_start_frame <= frame_index <= event.display_end_frame
    ]
    if not matches:
        return None
    return min(
        matches,
        key=lambda event: min(
            abs(frame_index - event.start_frame), abs(frame_index - event.end_frame)
        ),
    )


def annotation_support_mask(config: CandidateConfig, frame_index: int) -> np.ndarray:
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    event = active_annotation_event(config, frame_index)
    if event is None:
        return mask
    mask[:88, :] = True
    mask[238:, :] = True
    if event.start_frame <= frame_index <= event.end_frame:
        mask[:6, :] = True
        mask[-6:, :] = True
        mask[:, :6] = True
        mask[:, -6:] = True
    return mask


def render_annotated_frame(
    clean_frame: np.ndarray,
    config: CandidateConfig,
    frame_index: int,
) -> np.ndarray:
    event = active_annotation_event(config, frame_index)
    if event is None:
        return clean_frame.copy()
    overlay = clean_frame.copy()
    overlay[:88, :] = 8
    overlay[238:, :] = 8
    image = Image.fromarray(_rgb_blend(clean_frame, overlay, 0.82), mode="RGB")
    draw = ImageDraw.Draw(image)
    color = event.cue_color_rgb
    draw.rectangle((0, 0, 8, 87), fill=color)

    headline = f"TRANSITION {event.event_index + 1}/3  |  {event.type_label}"
    details = (
        f"START {event.start_frame:03d}   END {event.end_frame:03d}   "
        f"DURATION {event.duration_frames:02d} FRAME{'S' if event.duration_frames != 1 else ''}"
    )
    status = (
        "ACTIVE TRANSITION"
        if event.start_frame <= frame_index <= event.end_frame
        else "CONTEXT"
    )
    frame_line = f"CURRENT FRAME {frame_index:03d}  |  {status}"
    draw.text(
        (20, 7),
        headline,
        font=_FONT_HEADLINE,
        fill=(250, 250, 250),
        stroke_width=2,
        stroke_fill=(0, 0, 0),
    )
    draw.text((20, 37), details, font=_FONT_BODY, fill=color)
    draw.text((20, 63), frame_line, font=_FONT_SMALL, fill=(235, 235, 235))

    x0, x1 = 26, WIDTH - 26
    y = 260
    draw.line((x0, y, x1, y), fill=(130, 130, 130), width=5)

    def frame_to_x(value: int) -> int:
        return x0 + int(round((x1 - x0) * value / (NUM_FRAMES - 1)))

    start_x = frame_to_x(event.start_frame)
    end_x = frame_to_x(event.end_frame)
    current_x = frame_to_x(frame_index)
    draw.line((start_x, y, end_x, y), fill=color, width=8)
    draw.line((start_x, y - 13, start_x, y + 13), fill=(250, 250, 250), width=2)
    draw.line((end_x, y - 13, end_x, y + 13), fill=(250, 250, 250), width=2)
    draw.ellipse((current_x - 5, y - 5, current_x + 5, y + 5), fill=(255, 255, 255))
    draw.text((max(4, start_x - 22), 240), "START", font=_FONT_SMALL, fill=(245, 245, 245))
    draw.text((min(WIDTH - 38, end_x - 12), 269), "END", font=_FONT_SMALL, fill=(245, 245, 245))
    if event.start_frame <= frame_index <= event.end_frame:
        draw.rectangle((2, 2, WIDTH - 3, HEIGHT - 3), outline=color, width=4)
    return np.asarray(image, dtype=np.uint8)


def render_candidate_frames(config: CandidateConfig) -> tuple[np.ndarray, np.ndarray]:
    input_frames = np.empty((NUM_FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    target_frames = np.empty_like(input_frames)
    for frame_index in range(NUM_FRAMES):
        clean = render_clean_frame(config, frame_index)
        input_frames[frame_index] = clean
        target_frames[frame_index] = render_annotated_frame(clean, config, frame_index)
    return input_frames, target_frames


def write_video(path: str | Path, frames: Iterable[np.ndarray]) -> None:
    writer = imageio_ffmpeg.write_frames(
        str(Path(path)),
        (WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=16,
        ffmpeg_log_level="error",
        output_params=[
            "-crf",
            "10",
            "-preset",
            "medium",
            "-threads",
            "1",
            "-g",
            "1",
            "-bf",
            "0",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    try:
        for frame in frames:
            if frame.shape != (HEIGHT, WIDTH, 3) or frame.dtype != np.uint8:
                raise ValueError("video frame violates RGB media contract")
            writer.send(np.ascontiguousarray(frame).tobytes())
    finally:
        writer.close()
