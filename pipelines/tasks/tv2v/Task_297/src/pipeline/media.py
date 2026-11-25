"""Task 297 source decoding, deterministic rendering, and media validation."""

from __future__ import annotations

import json
import subprocess
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as coco_mask

from .config import (
    CODEC,
    CONTOUR_WIDTH,
    CRF,
    ENDPOINT_ALPHA,
    ENDPOINT_BGR,
    ENDPOINT_BOX_WIDTH,
    FPS,
    HEADER_FONT_PX,
    HEADER_HEIGHT,
    HEADER_MIN_FONT_PX,
    LEFT_ALPHA,
    LEFT_BGR,
    PIXEL_FORMAT,
    PRESET,
    RIGHT_ALPHA,
    RIGHT_BGR,
    TEXT_STROKE_PX,
    TIMELINE_BAR_HEIGHT,
    TIMELINE_TOP_MARGIN,
)
from .models import Candidate, display_object_name


def locate_video(video_root: Path, candidate: Candidate) -> Path:
    choices = [
        video_root / candidate.participant_id / f"{candidate.video_id}.mp4",
        video_root / f"{candidate.video_id}.mp4",
        video_root / candidate.video_id / f"{candidate.video_id}.mp4",
    ]
    for path in choices:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "source video not found; checked " + ", ".join(str(path) for path in choices)
    )


def load_hand_data(archive: zipfile.ZipFile, candidate: Candidate) -> dict[str, Any]:
    with archive.open(candidate.hand_contours_member) as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("hand contour JSON must be an object")
    return value


def load_endpoint_mask(
    archive: zipfile.ZipFile,
    candidate: Candidate,
) -> np.ndarray:
    encoded = np.frombuffer(
        archive.read(candidate.endpoint_mask_member), dtype=np.uint8
    )
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"cannot decode {candidate.endpoint_mask_member}")
    return image > 0


def decode_hand_mask(value: dict[str, Any]) -> np.ndarray:
    encoded = {
        "size": value["size"],
        "counts": value["counts"].encode("utf-8"),
    }
    mask = coco_mask.decode(encoded)
    if mask.ndim != 2:
        raise ValueError("hand mask must decode to two dimensions")
    return mask.astype(bool)


def overlay_mask(
    frame: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float,
    contour_width: int,
) -> None:
    if mask.shape != frame.shape[:2]:
        raise ValueError("mask/source geometry mismatch")
    if not np.any(mask):
        return
    color_array = np.asarray(color, dtype=np.float32)
    pixels = frame[mask].astype(np.float32)
    frame[mask] = np.clip(
        (1.0 - alpha) * pixels + alpha * color_array,
        0,
        255,
    ).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(frame, contours, -1, color, contour_width, cv2.LINE_AA)


def _phase(candidate: Candidate, frame_number: int) -> tuple[str, tuple[int, int, int]]:
    if frame_number < candidate.primed_frame:
        return "CONTEXT", (185, 185, 185)
    if frame_number < candidate.interaction_frame:
        return "GAZE PRIMING", (0, 215, 255)
    return candidate.event_name.upper(), (80, 220, 120)


@lru_cache(maxsize=256)
def _text_patch(
    text: str,
    font_size: int,
    color_bgr: tuple[int, int, int],
    stroke_width: int,
) -> np.ndarray:
    """Render one deterministic antialiased sans-serif label as BGRA."""
    font = ImageFont.load_default(size=font_size)
    probe = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.textbbox(
        (0, 0),
        text,
        font=font,
        stroke_width=stroke_width,
    )
    width = max(1, bbox[2] - bbox[0])
    height = max(1, bbox[3] - bbox[1])
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0], 255)
    draw.text(
        (-bbox[0], -bbox[1]),
        text,
        font=font,
        fill=color_rgb,
        stroke_width=stroke_width,
        stroke_fill=(0, 0, 0, 255),
    )
    rgba = np.asarray(image, dtype=np.uint8)
    return rgba[:, :, [2, 1, 0, 3]].copy()


def _draw_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    font_size: int,
    color_bgr: tuple[int, int, int],
    *,
    stroke_width: int = TEXT_STROKE_PX,
) -> tuple[int, int]:
    patch = _text_patch(text, font_size, color_bgr, stroke_width)
    x, y = origin
    patch_height, patch_width = patch.shape[:2]
    frame_x0 = max(0, x)
    frame_y0 = max(0, y)
    frame_x1 = min(frame.shape[1], x + patch_width)
    frame_y1 = min(frame.shape[0], y + patch_height)
    if frame_x0 >= frame_x1 or frame_y0 >= frame_y1:
        return patch_width, patch_height
    patch_x0 = frame_x0 - x
    patch_y0 = frame_y0 - y
    patch_x1 = patch_x0 + frame_x1 - frame_x0
    patch_y1 = patch_y0 + frame_y1 - frame_y0
    clipped = patch[patch_y0:patch_y1, patch_x0:patch_x1]
    alpha = clipped[:, :, 3:4].astype(np.float32) / 255.0
    destination = frame[frame_y0:frame_y1, frame_x0:frame_x1].astype(np.float32)
    frame[frame_y0:frame_y1, frame_x0:frame_x1] = np.clip(
        destination * (1.0 - alpha) + clipped[:, :, :3].astype(np.float32) * alpha,
        0,
        255,
    ).astype(np.uint8)
    return patch_width, patch_height


def _fit_header_label(
    candidate: Candidate,
    phase: str,
    available_width: int,
) -> tuple[str, int]:
    object_text = display_object_name(candidate.object_name).upper()
    suffix = f"   PHASE: {phase}"
    for font_size in range(HEADER_FONT_PX, HEADER_MIN_FONT_PX - 1, -1):
        label = f"OBJECT: {object_text}{suffix}"
        if (
            _text_patch(label, font_size, (255, 255, 255), TEXT_STROKE_PX).shape[1]
            <= available_width
        ):
            return label, font_size
    while object_text:
        object_text = object_text[:-1].rstrip()
        label = f"OBJECT: {object_text}...{suffix}"
        if (
            _text_patch(
                label, HEADER_MIN_FONT_PX, (255, 255, 255), TEXT_STROKE_PX
            ).shape[1]
            <= available_width
        ):
            return label, HEADER_MIN_FONT_PX
    raise ValueError("frame is too narrow for the Task 297 header")


def _render_header(frame: np.ndarray, candidate: Candidate, frame_number: int) -> None:
    phase, color = _phase(candidate, frame_number)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], HEADER_HEIGHT), (12, 14, 18), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    label, font_size = _fit_header_label(candidate, phase, frame.shape[1] - 72)
    patch_height = _text_patch(label, font_size, color, TEXT_STROKE_PX).shape[0]
    _draw_text(
        frame,
        label,
        (36, max(0, (HEADER_HEIGHT - patch_height) // 2)),
        font_size,
        color,
    )


def _render_timeline(
    frame: np.ndarray, candidate: Candidate, frame_number: int
) -> None:
    x0, x1 = 68, frame.shape[1] - 68
    y0 = HEADER_HEIGHT + TIMELINE_TOP_MARGIN
    y1 = y0 + TIMELINE_BAR_HEIGHT

    def xpos(source_frame: int) -> int:
        denominator = max(1, candidate.window_end_frame - candidate.window_start_frame)
        fraction = (source_frame - candidate.window_start_frame) / denominator
        return int(round(x0 + fraction * (x1 - x0)))

    primed_x = xpos(candidate.primed_frame)
    interaction_x = xpos(candidate.interaction_frame)
    if primed_x > x0:
        cv2.rectangle(frame, (x0, y0), (primed_x - 1, y1), (150, 150, 150), -1)
    if interaction_x > primed_x:
        cv2.rectangle(
            frame,
            (primed_x, y0),
            (interaction_x - 1, y1),
            (0, 180, 230),
            -1,
        )
    cv2.rectangle(frame, (interaction_x, y0), (x1, y1), (65, 185, 95), -1)
    now_x = xpos(frame_number)
    cv2.line(frame, (now_x, y0 - 8), (now_x, y1 + 8), (255, 255, 255), 4)


def render_target_frame(
    source: np.ndarray,
    candidate: Candidate,
    frame_number: int,
    hand_data: dict[str, Any],
    endpoint_mask: np.ndarray,
) -> np.ndarray:
    target = source.copy()
    record = hand_data[str(frame_number)]
    if "left" in record:
        overlay_mask(
            target,
            decode_hand_mask(record["left"]),
            LEFT_BGR,
            LEFT_ALPHA,
            CONTOUR_WIDTH,
        )
    if "right" in record:
        overlay_mask(
            target,
            decode_hand_mask(record["right"]),
            RIGHT_BGR,
            RIGHT_ALPHA,
            CONTOUR_WIDTH,
        )
    if frame_number == candidate.interaction_frame:
        overlay_mask(
            target,
            endpoint_mask,
            ENDPOINT_BGR,
            ENDPOINT_ALPHA,
            ENDPOINT_BOX_WIDTH,
        )
        x0, y0, x1, y1 = (int(round(value)) for value in candidate.endpoint_bbox)
        x0 = max(0, min(target.shape[1] - 1, x0))
        x1 = max(0, min(target.shape[1] - 1, x1))
        y0 = max(0, min(target.shape[0] - 1, y0))
        y1 = max(0, min(target.shape[0] - 1, y1))
        cv2.rectangle(target, (x0, y0), (x1, y1), ENDPOINT_BGR, ENDPOINT_BOX_WIDTH)
    _render_header(target, candidate, frame_number)
    _render_timeline(target, candidate, frame_number)
    return target


def _ffmpeg_writer(path: Path, width: int, height: int) -> subprocess.Popen[bytes]:
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        f"{FPS:.8f}",
        "-i",
        "-",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        CODEC,
        "-preset",
        PRESET,
        "-crf",
        str(CRF),
        "-pix_fmt",
        PIXEL_FORMAT,
        "-threads",
        "1",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def _write_frame(handle: BinaryIO | None, frame: np.ndarray) -> None:
    if handle is None:
        raise RuntimeError("ffmpeg stdin is unavailable")
    handle.write(np.ascontiguousarray(frame).tobytes())


def render_sample(
    *,
    candidate: Candidate,
    source_video: Path,
    hand_data: dict[str, Any],
    endpoint_mask: np.ndarray,
    input_path: Path,
    target_path: Path,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise ValueError(f"cannot open source video: {source_video}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if width <= 0 or height <= 0 or abs(source_fps - FPS) > 0.01:
        capture.release()
        raise ValueError("source geometry or FPS does not match the Task contract")
    if endpoint_mask.shape != (height, width):
        capture.release()
        raise ValueError("endpoint mask geometry does not match source video")
    capture.set(cv2.CAP_PROP_POS_FRAMES, candidate.window_start_frame)
    input_writer = _ffmpeg_writer(input_path, width, height)
    target_writer = _ffmpeg_writer(target_path, width, height)
    produced = 0
    error: BaseException | None = None
    try:
        for frame_number in range(
            candidate.window_start_frame,
            candidate.window_end_frame + 1,
        ):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"source decode failed at frame {frame_number}")
            decoded_position = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES)))
            if decoded_position != frame_number + 1:
                raise ValueError(
                    f"source seek drift at frame {frame_number}: "
                    f"decoder position is {decoded_position}"
                )
            if str(frame_number) not in hand_data:
                raise ValueError(f"missing hand record at frame {frame_number}")
            target = render_target_frame(
                frame,
                candidate,
                frame_number,
                hand_data,
                endpoint_mask,
            )
            _write_frame(input_writer.stdin, frame)
            _write_frame(target_writer.stdin, target)
            produced += 1
    except BaseException as caught:
        error = caught
    finally:
        capture.release()
        for process in (input_writer, target_writer):
            if process.stdin is not None:
                process.stdin.close()
            return_code = process.wait()
            if return_code != 0 and error is None:
                error = RuntimeError(f"ffmpeg failed with exit code {return_code}")
    if error is not None:
        raise error
    if produced != candidate.num_frames:
        raise ValueError("generated frame count mismatch")
    return {
        "width": width,
        "height": height,
        "fps": FPS,
        "num_frames": produced,
    }


def probe_video(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open generated video: {path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame.shape[:2] != (height, width):
            capture.release()
            raise ValueError("decoded frame geometry changed")
        frames += 1
    capture.release()
    if min(width, height, frames, fps) <= 0:
        raise ValueError(f"invalid generated media: {path}")
    return {"width": width, "height": height, "fps": fps, "num_frames": frames}


def validate_media_pair(
    input_path: Path,
    target_path: Path,
    expected_frames: int,
) -> dict[str, dict[str, Any]]:
    input_media = probe_video(input_path)
    target_media = probe_video(target_path)
    if input_media != target_media:
        raise ValueError("Input and Target media properties differ")
    if input_media["num_frames"] != expected_frames:
        raise ValueError("generated media frame count does not match candidate")
    if abs(float(input_media["fps"]) - FPS) > 0.01:
        raise ValueError("generated media FPS does not match Task contract")
    input_capture = cv2.VideoCapture(str(input_path))
    target_capture = cv2.VideoCapture(str(target_path))
    changed = 0
    while True:
        input_ok, input_frame = input_capture.read()
        target_ok, target_frame = target_capture.read()
        if input_ok != target_ok:
            raise ValueError("Input/Target decode lengths diverged")
        if not input_ok:
            break
        if float(np.mean(cv2.absdiff(input_frame, target_frame))) > 0.5:
            changed += 1
    input_capture.release()
    target_capture.release()
    if changed == 0:
        raise ValueError("Target is unexpectedly identical to Input")
    return {"input": input_media, "target": target_media}
