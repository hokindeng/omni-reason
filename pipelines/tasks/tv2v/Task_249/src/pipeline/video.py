"""Deterministic Task 249 rendering, encoding, and decoded-pixel verification."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import hashlib
from pathlib import Path
import subprocess

import av
import cv2
import imageio_ffmpeg
import numpy as np

from .config import (
    BANNER_BGR,
    BANNER_HEIGHT_RATIO,
    BANNER_MIN_HEIGHT,
    BANNER_START_INDEX,
    BOX_BGR,
    BOX_MIN_INTERIOR,
    BOX_PADDING,
    BOX_THICKNESS,
    ENCODER_CODEC,
    ENCODER_PIXEL_FORMAT,
    ENCODER_PRESET,
    ENCODER_PROFILE,
    ENCODER_QUANTIZER,
    OBSERVATION_FRAMES,
    OUTPUT_HEIGHT,
    PRESENTATION_FPS,
    TEXT_BGR,
    TEXT_FONT,
    TEXT_LINE_GAP,
    TEXT_MARGIN,
    TEXT_MAX_SCALE,
    TEXT_MIN_SCALE,
    TEXT_THICKNESS,
    VIDEO_TRACK_TIMESCALE,
    banner_lines,
    banner_text,
)
from .frame_cache import cache_frame_path, scaled_width
from .models import Candidate


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: int
    num_frames: int
    bytes: int
    sha256: str
    codec: str
    profile: str
    pixel_format: str
    frame_bgr_sha256: tuple[str, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_sha256(frame: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(frame)).cast("B")).hexdigest()


def load_cached_observation(
    frame_cache: str | Path,
    candidate: Candidate,
) -> tuple[np.ndarray, ...]:
    root = Path(frame_cache)
    width = scaled_width(candidate.frame_width, candidate.frame_height)
    frames: list[np.ndarray] = []
    for number in range(
        candidate.observation_start_clip_frame, candidate.clip_frame + 1
    ):
        path = cache_frame_path(root, candidate.clip_uid, number)
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(f"missing or unreadable frame-cache image: {path}")
        if frame.dtype != np.uint8 or frame.shape != (OUTPUT_HEIGHT, width, 3):
            raise ValueError(f"frame-cache geometry mismatch: {path}: {frame.shape}")
        frames.append(np.ascontiguousarray(frame))
    if len(frames) != OBSERVATION_FRAMES:
        raise ValueError(
            f"observation cache did not yield exactly {OBSERVATION_FRAMES} frames"
        )
    return tuple(frames)


def _expanded_axis(
    start: int,
    end: int,
    *,
    limit: int,
    thickness: int,
) -> tuple[int, int]:
    line_margin = (thickness + 1) // 2
    minimum = line_margin
    maximum = limit - 1 - line_margin
    if maximum <= minimum:
        raise ValueError("frame is too small for a complete bounding box")
    expanded_start = max(minimum, start - BOX_PADDING)
    expanded_end = min(maximum, end + BOX_PADDING)
    required_span = BOX_MIN_INTERIOR + 2 * thickness
    missing = required_span - (expanded_end - expanded_start + 1)
    if missing > 0:
        grow_before = min((missing + 1) // 2, expanded_start - minimum)
        expanded_start -= grow_before
        missing -= grow_before
        grow_after = min(missing, maximum - expanded_end)
        expanded_end += grow_after
        missing -= grow_after
        if missing > 0:
            grow_before = min(missing, expanded_start - minimum)
            expanded_start -= grow_before
            missing -= grow_before
    if missing > 0:
        raise ValueError("frame is too small for the minimum bounding-box interior")
    return expanded_start, expanded_end


def rendered_bbox(candidate: Candidate, width: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = candidate.obj.box_xyxy
    sx = width / candidate.frame_width
    sy = OUTPUT_HEIGHT / candidate.frame_height
    left = max(0, min(width - 2, int(np.floor(x1 * sx))))
    top = max(0, min(OUTPUT_HEIGHT - 2, int(np.floor(y1 * sy))))
    right = max(left + 1, min(width - 1, int(np.ceil(x2 * sx)) - 1))
    bottom = max(top + 1, min(OUTPUT_HEIGHT - 1, int(np.ceil(y2 * sy)) - 1))
    left, right = _expanded_axis(
        left,
        right,
        limit=width,
        thickness=BOX_THICKNESS,
    )
    top, bottom = _expanded_axis(
        top,
        bottom,
        limit=OUTPUT_HEIGHT,
        thickness=BOX_THICKNESS,
    )
    return left, top, right, bottom


def fitted_text_scale(
    lines: tuple[str, ...],
    width: int,
    banner_height: int,
) -> float:
    if not lines:
        raise ValueError("banner requires at least one text line")
    scale = TEXT_MAX_SCALE
    while scale >= TEXT_MIN_SCALE - 1e-9:
        metrics = [
            cv2.getTextSize(line, TEXT_FONT, scale, TEXT_THICKNESS)
            for line in lines
        ]
        text_width = max(size[0][0] for size in metrics)
        text_height = sum(size[0][1] + size[1] for size in metrics)
        text_height += TEXT_LINE_GAP * (len(lines) - 1)
        if (
            text_width <= width - 2 * TEXT_MARGIN
            and text_height <= banner_height - 2 * TEXT_MARGIN
        ):
            return round(scale, 2)
        scale -= 0.01
    raise ValueError(f"readable banner text does not fit without truncation: {lines!r}")


def render_target(
    source_frames: tuple[np.ndarray, ...],
    candidate: Candidate,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...], dict[str, object]]:
    if len(source_frames) != OBSERVATION_FRAMES:
        raise ValueError(
            f"source observation must contain exactly {OBSERVATION_FRAMES} frames"
        )
    height, width = source_frames[0].shape[:2]
    if height != OUTPUT_HEIGHT or any(
        frame.shape != source_frames[0].shape for frame in source_frames
    ):
        raise ValueError("source observation geometry changes")
    lines = banner_lines(
        candidate.obj.noun_name,
        candidate.obj.verb_name,
        candidate.obj.time_to_contact,
    )
    text = banner_text(
        candidate.obj.noun_name,
        candidate.obj.verb_name,
        candidate.obj.time_to_contact,
    )
    banner_height = max(BANNER_MIN_HEIGHT, int(round(height * BANNER_HEIGHT_RATIO)))
    scale = fitted_text_scale(lines, width, banner_height)
    bbox = rendered_bbox(candidate, width)
    thickness = BOX_THICKNESS
    top_overlap = max(0, min(bbox[3], banner_height - 1) - max(bbox[1], 0) + 1)
    bottom_start = height - banner_height
    bottom_overlap = max(
        0,
        min(bbox[3], height - 1) - max(bbox[1], bottom_start) + 1,
    )
    if top_overlap <= bottom_overlap:
        banner_y_start = 0
        banner_placement = "top"
    else:
        banner_y_start = bottom_start
        banner_placement = "bottom"
    banner_y_end = banner_y_start + banner_height
    targets = [frame.copy() for frame in source_frames]
    masks = [np.zeros((height, width), dtype=np.uint8) for _ in source_frames]

    metrics = [
        cv2.getTextSize(line, TEXT_FONT, scale, TEXT_THICKNESS)
        for line in lines
    ]
    text_block_height = sum(size[0][1] + size[1] for size in metrics)
    text_block_height += TEXT_LINE_GAP * (len(lines) - 1)
    first_baseline_y = (
        banner_y_start
        + (banner_height - text_block_height) // 2
        + metrics[0][0][1]
    )
    for index in range(BANNER_START_INDEX, OBSERVATION_FRAMES):
        targets[index][banner_y_start:banner_y_end, :] = BANNER_BGR
        masks[index][banner_y_start:banner_y_end, :] = 1
        baseline_y = first_baseline_y
        for line, ((text_width, text_height), baseline) in zip(lines, metrics):
            text_x = max(TEXT_MARGIN, (width - text_width) // 2)
            cv2.putText(
                targets[index],
                line,
                (text_x, baseline_y),
                TEXT_FONT,
                scale,
                TEXT_BGR,
                TEXT_THICKNESS,
                lineType=cv2.LINE_AA,
            )
            baseline_y += text_height + baseline + TEXT_LINE_GAP

    cv2.rectangle(
        targets[-1], bbox[:2], bbox[2:], BOX_BGR, thickness, lineType=cv2.LINE_8
    )
    cv2.rectangle(masks[-1], bbox[:2], bbox[2:], 1, thickness, lineType=cv2.LINE_8)
    return (
        tuple(np.ascontiguousarray(frame) for frame in targets),
        tuple(mask.astype(bool) for mask in masks),
        {
            "banner_text": text,
            "banner_lines": list(lines),
            "banner_height": banner_height,
            "banner_placement": banner_placement,
            "banner_y_start": banner_y_start,
            "banner_y_end_exclusive": banner_y_end,
            "banner_start_frame_index": BANNER_START_INDEX,
            "text_scale": scale,
            "rendered_bbox_xyxy": list(bbox),
            "box_thickness": thickness,
            "box_padding": BOX_PADDING,
            "box_minimum_interior": BOX_MIN_INTERIOR,
        },
    )


def _ffmpeg_command(path: Path, width: int, height: int) -> list[str]:
    return [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(PRESENTATION_FPS),
        "-i",
        "pipe:0",
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        ENCODER_CODEC,
        "-preset",
        ENCODER_PRESET,
        "-qp",
        str(ENCODER_QUANTIZER),
        "-pix_fmt",
        ENCODER_PIXEL_FORMAT,
        "-profile:v",
        ENCODER_PROFILE,
        "-threads",
        "1",
        "-bf",
        "0",
        "-g",
        "10000",
        "-keyint_min",
        "10000",
        "-sc_threshold",
        "0",
        "-r",
        str(PRESENTATION_FPS),
        "-fps_mode",
        "cfr",
        "-video_track_timescale",
        str(VIDEO_TRACK_TIMESCALE),
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(path),
    ]


def encode_video(frames: tuple[np.ndarray, ...], path: str | Path) -> None:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite video: {output}")
    if len(frames) != OBSERVATION_FRAMES:
        raise ValueError(f"video must contain exactly {OBSERVATION_FRAMES} frames")
    first = frames[0]
    if first.dtype != np.uint8 or first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("video frames must be HxWx3 uint8 BGR")
    height, width = first.shape[:2]
    if (
        height != OUTPUT_HEIGHT
        or width % 2
        or any(frame.shape != first.shape for frame in frames)
    ):
        raise ValueError("video frame geometry is invalid or changes")
    process = subprocess.Popen(
        _ffmpeg_command(output, width, height),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(memoryview(np.ascontiguousarray(frame)).cast("B"))
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    finally:
        if process.stderr is not None:
            process.stderr.close()
    if return_code != 0:
        output.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg failed with exit {return_code}: "
            f"{stderr.decode('utf-8', errors='replace')}"
        )


def inspect_video(path: str | Path) -> tuple[VideoFacts, tuple[np.ndarray, ...]]:
    source = Path(path)
    frames: list[np.ndarray] = []
    pts: list[int] = []
    with av.open(str(source), mode="r") as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != 0:
            raise ValueError(
                f"canonical output must have one video and no audio: {source}"
            )
        stream = container.streams.video[0]
        if stream.average_rate is None or Fraction(stream.average_rate) != Fraction(
            PRESENTATION_FPS, 1
        ):
            raise ValueError(f"output FPS mismatch: {source}: {stream.average_rate}")
        if stream.time_base != Fraction(1, VIDEO_TRACK_TIMESCALE):
            raise ValueError(f"output time base mismatch: {source}: {stream.time_base}")
        codec = str(stream.codec_context.name or "")
        profile = str(stream.profile or "")
        pixel_format = str(stream.codec_context.pix_fmt or "")
        if codec != "h264" or pixel_format != ENCODER_PIXEL_FORMAT:
            raise ValueError(
                f"output codec/pixel format mismatch: {source}: {codec}/{pixel_format}"
            )
        for frame in container.decode(video=0):
            if frame.pts is None:
                raise ValueError(f"output frame has no PTS: {source}")
            pts.append(frame.pts)
            frames.append(np.ascontiguousarray(frame.to_ndarray(format="bgr24")))
    if len(frames) != OBSERVATION_FRAMES:
        raise ValueError(f"output frame count mismatch: {source}: {len(frames)}")
    if any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError(f"output frame geometry changes: {source}")
    expected_step = VIDEO_TRACK_TIMESCALE // PRESENTATION_FPS
    if pts != list(range(0, OBSERVATION_FRAMES * expected_step, expected_step)):
        raise ValueError(f"output PTS mismatch: {source}: {pts[:3]}")
    facts = VideoFacts(
        width=frames[0].shape[1],
        height=frames[0].shape[0],
        fps=PRESENTATION_FPS,
        num_frames=len(frames),
        bytes=source.stat().st_size,
        sha256=_sha256(source),
        codec=codec,
        profile=profile,
        pixel_format=pixel_format,
        frame_bgr_sha256=tuple(_frame_sha256(frame) for frame in frames),
    )
    return facts, tuple(frames)


def verify_encoded_pair(
    input_video: str | Path,
    target_video: str | Path,
    change_masks: tuple[np.ndarray, ...],
    *,
    expected_source_frames: tuple[np.ndarray, ...] | None = None,
    expected_target_frames: tuple[np.ndarray, ...] | None = None,
) -> tuple[VideoFacts, VideoFacts, dict[str, float | int]]:
    input_facts, inputs = inspect_video(input_video)
    target_facts, targets = inspect_video(target_video)
    if (
        input_facts.width != target_facts.width
        or input_facts.height != target_facts.height
        or len(change_masks) != OBSERVATION_FRAMES
    ):
        raise ValueError("Input/Target/change-mask geometry mismatch")
    outside_max = 0
    changed_inside = 0
    changed_frames: list[int] = []
    for index, (input_frame, target_frame, mask) in enumerate(
        zip(inputs, targets, change_masks)
    ):
        if mask.shape != input_frame.shape[:2]:
            raise ValueError("change-mask geometry mismatch")
        delta = np.abs(input_frame.astype(np.int16) - target_frame.astype(np.int16))
        outside = ~mask
        if np.any(outside):
            outside_max = max(outside_max, int(delta[outside].max()))
        changed = np.any(delta != 0, axis=2)
        if np.any(changed):
            changed_frames.append(index)
        changed_inside += int(np.count_nonzero(changed & mask))
    if outside_max != 0:
        raise ValueError(f"decoded pixels changed outside banner/box: {outside_max}")
    if changed_frames != list(range(BANNER_START_INDEX, OBSERVATION_FRAMES)):
        raise ValueError(f"Target changed on wrong frames: {changed_frames}")
    if changed_inside == 0:
        raise ValueError("declared overlays produced no decoded change")

    source_max = 0
    source_mean = 0.0
    if expected_source_frames is not None:
        if len(expected_source_frames) != OBSERVATION_FRAMES:
            raise ValueError("expected source frame count mismatch")
        errors: list[float] = []
        for observed, expected in zip(inputs, expected_source_frames):
            if observed.shape != expected.shape:
                raise ValueError("encoded Input geometry differs from frame cache")
            delta = np.abs(observed.astype(np.int16) - expected.astype(np.int16))
            source_max = max(source_max, int(delta.max()))
            errors.append(float(np.mean(delta, dtype=np.float64)))
        source_mean = float(np.mean(errors, dtype=np.float64))
        if source_max > 3 or source_mean > 0.6:
            raise ValueError(
                f"encoded Input exceeds source-frame error policy: max={source_max}, mean={source_mean}"
            )
    target_max = 0
    target_mean = 0.0
    if expected_target_frames is not None:
        if len(expected_target_frames) != OBSERVATION_FRAMES:
            raise ValueError("expected target frame count mismatch")
        target_errors: list[float] = []
        for observed, expected in zip(targets, expected_target_frames):
            if observed.shape != expected.shape:
                raise ValueError(
                    "encoded Target geometry differs from deterministic render"
                )
            delta = np.abs(observed.astype(np.int16) - expected.astype(np.int16))
            target_max = max(target_max, int(delta.max()))
            target_errors.append(float(np.mean(delta, dtype=np.float64)))
        target_mean = float(np.mean(target_errors, dtype=np.float64))
        if target_max > 3 or target_mean > 0.6:
            raise ValueError(
                "encoded Target exceeds deterministic-render error policy: "
                f"max={target_max}, mean={target_mean}"
            )
    return (
        input_facts,
        target_facts,
        {
            "overlay_exterior_max_channel_delta": outside_max,
            "changed_overlay_pixels": changed_inside,
            "source_max_channel_delta": source_max,
            "source_mean_absolute_error": source_mean,
            "target_max_channel_delta": target_max,
            "target_mean_absolute_error": target_mean,
        },
    )
