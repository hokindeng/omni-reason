"""Task 490 full-video step timeline overlay generation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    LABEL_BOX_ALPHA,
    LABEL_MAX_SIZE,
    LABEL_MIN_SIZE,
    LABEL_PAD_X,
    LABEL_PAD_Y,
    LABEL_SIDE_MARGIN,
    LABEL_TOP_MARGIN,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    TIMELINE_BOTTOM_MARGIN,
    TIMELINE_HEIGHT,
    TIMELINE_LEFT,
    TIMELINE_RIGHT_MARGIN,
)

CANONICAL_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


@dataclass(frozen=True)
class StepSpan:
    start: float
    end: float
    label: str

    @property
    def display_label(self) -> str:
        parts = self.label.split("_", 1)
        if len(parts) == 2 and parts[0].isdigit():
            return parts[1].replace("_", " ")
        return self.label.replace("_", " ")


@dataclass(frozen=True)
class SourceSample:
    video_path: Path
    annotation_path: Path
    source_id: str
    sample_id: str
    s3_uri: str
    split: str


def index_files(root: Path, pattern: str) -> dict[str, Path]:
    return {path.name: path for path in sorted(root.rglob(pattern))}


def discover_sources(
    raw_root: Path,
    limit: int,
    candidate_indices: list[int] | None = None,
) -> list[SourceSample]:
    if not raw_root.exists():
        raise FileNotFoundError(raw_root)
    videos = sorted(raw_root.rglob("*_480.mp4"))
    if not videos:
        raise ValueError(f"no raw videos found under {raw_root}")
    annotations = index_files(raw_root, "AS_*.json")
    matched: list[SourceSample] = []
    for video_path in videos:
        stem = video_path.stem
        source_id = stem[:-4] if stem.endswith("_480") else stem
        annotation = annotations.get(f"AS_{source_id}.json")
        if annotation is None:
            continue
        rel = video_path.relative_to(raw_root)
        split = rel.parts[0] if rel.parts else "main"
        matched.append(
            SourceSample(
                video_path=video_path,
                annotation_path=annotation,
                source_id=source_id,
                sample_id=source_id,
                s3_uri=f"{RAW_PREFIX}/{rel.as_posix()}",
                split=split,
            )
        )
    if not matched:
        raise ValueError("no video/annotation pairs matched by stem")
    if candidate_indices is None:
        return matched[:limit]
    if any(index < 1 or index > len(matched) for index in candidate_indices):
        raise ValueError(
            f"candidate indices must be between 1 and {len(matched)}: {candidate_indices}"
        )
    selected = [matched[index - 1] for index in candidate_indices[:limit]]
    if not selected:
        raise ValueError("candidate selection is empty")
    return selected


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_steps(annotation: dict[str, Any]) -> list[StepSpan]:
    metadata = annotation.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("annotation metadata is invalid")
    options = annotation["attribute"]["1"]["options"]
    spans: list[StepSpan] = []
    for item in metadata.values():
        start, end = item["z"]
        raw_label = str(item["av"]["1"])
        # IndEgo VIA exports use both option IDs and literal option values.
        # Accept either representation while preserving the annotation text.
        label = str(options.get(raw_label, raw_label))
        spans.append(StepSpan(float(start), float(end), label))
    spans.sort(key=lambda step: (step.start, step.end, step.label))
    return spans


def load_font(font_path: Path, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path), size=size)


def fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: Path,
    *,
    max_width: int,
    max_size: int,
    min_size: int,
) -> ImageFont.FreeTypeFont:
    for size in range(max_size, min_size - 1, -1):
        font = load_font(font_path, size)
        bbox = draw.textbbox((0, 0), text, font=font, stroke_width=2)
        if bbox[2] - bbox[0] <= max_width:
            return font
    return load_font(font_path, min_size)


def split_long_token(draw: ImageDraw.ImageDraw, token: str, font: ImageFont.FreeTypeFont, *, max_width: int) -> list[str]:
    if draw.textbbox((0, 0), token, font=font, stroke_width=2)[2] <= max_width:
        return [token]
    pieces: list[str] = []
    current = ""
    for char in token:
        candidate = current + char
        if current and draw.textbbox((0, 0), candidate, font=font, stroke_width=2)[2] > max_width:
            pieces.append(current)
            current = char
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def wrap_text_to_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    *,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return [text]
    lines: list[str] = []
    current = ""
    for raw_word in words:
        for word in split_long_token(draw, raw_word, font, max_width=max_width):
            candidate = word if not current else f"{current} {word}"
            bbox = draw.multiline_textbbox((0, 0), candidate, font=font, spacing=2, stroke_width=2)
            if bbox[2] - bbox[0] <= max_width:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = word
    if current:
        lines.append(current)
    return lines


def fit_wrapped_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: Path,
    *,
    max_width: int,
    max_height: int,
    max_size: int,
    min_size: int,
) -> tuple[ImageFont.FreeTypeFont, list[str]]:
    for size in range(max_size, min_size - 1, -1):
        font = load_font(font_path, size)
        lines = wrap_text_to_width(draw, text, font, max_width=max_width)
        bbox = draw.multiline_textbbox((0, 0), "\n".join(lines), font=font, spacing=2, stroke_width=2)
        if bbox[2] - bbox[0] <= max_width and bbox[3] - bbox[1] <= max_height:
            return font, lines
    font = load_font(font_path, min_size)
    return font, wrap_text_to_width(draw, text, font, max_width=max_width)


def ensure_font(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    font_path = cache_dir / "DejaVuSans-Bold.ttf"
    if not font_path.exists():
        urllib.request.urlretrieve(
            "https://cdn.jsdelivr.net/npm/@vintproykt/dejavu-fonts-ttf@2.37.0/ttf/DejaVuSans-Bold.ttf",
            font_path,
        )
    return font_path


def resolve_ffmpeg_exe() -> str:
    env_path = os.environ.get("TV2V_FFMPEG")
    if env_path:
        return env_path
    local = Path(__file__).resolve().parents[5] / ".tmp" / "pydeps" / "imageio_ffmpeg" / "binaries" / "ffmpeg-win-x86_64-v7.1.exe"
    if local.exists():
        return str(local)
    system = shutil.which("ffmpeg")
    if system:
        return system
    raise RuntimeError("ffmpeg executable not found")


def video_properties(video_path: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 10.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"invalid video dimensions for {video_path}: {width}x{height}")
    return fps, width, height, declared_frames


def active_step_at(steps: list[StepSpan], timestamp: float) -> StepSpan | None:
    active = None
    for step in steps:
        if step.start <= timestamp < step.end:
            active = step
    return active


def make_timeline_frame(
    frame: np.ndarray,
    steps: list[StepSpan],
    current_step: StepSpan | None,
    current_time: float,
    clip_start: float,
    clip_end: float,
    font_path: Path,
) -> np.ndarray:
    h, w = frame.shape[:2]
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image, "RGBA")

    if current_step is not None:
        current_text = current_step.display_label
        label_max_width = max(240, w - LABEL_SIDE_MARGIN * 2)
        label_font, label_lines = fit_wrapped_font(
            draw,
            current_text,
            font_path,
            max_width=label_max_width,
            max_height=int(h * 0.22),
            max_size=LABEL_MAX_SIZE,
            min_size=LABEL_MIN_SIZE,
        )
        label_text = "\n".join(label_lines)
        bbox = draw.multiline_textbbox((0, 0), label_text, font=label_font, spacing=3, stroke_width=2)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        box_w = min(w - LABEL_SIDE_MARGIN * 2, text_w + LABEL_PAD_X * 2)
        box_x0 = max(LABEL_SIDE_MARGIN, (w - box_w) // 2)
        box_x1 = min(w - LABEL_SIDE_MARGIN, box_x0 + box_w)
        box_y0 = LABEL_TOP_MARGIN
        box_y1 = box_y0 + text_h + LABEL_PAD_Y * 2
        draw.rectangle([box_x0, box_y0, box_x1, box_y1], fill=(0, 0, 0, LABEL_BOX_ALPHA))
        draw.multiline_text(
            (box_x0 + (box_w - text_w) / 2 - bbox[0], box_y0 + LABEL_PAD_Y - bbox[1]),
            label_text,
            font=label_font,
            fill=(255, 255, 255, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 255),
            spacing=3,
            align="center",
        )

    bar_y0 = h - TIMELINE_HEIGHT - TIMELINE_BOTTOM_MARGIN
    bar_y1 = h - TIMELINE_BOTTOM_MARGIN
    draw.rectangle([8, bar_y0, w - 8, bar_y1], fill=(0, 0, 0, 122))
    track_y = bar_y0 + TIMELINE_HEIGHT // 2
    track_left = TIMELINE_LEFT
    track_right = w - TIMELINE_RIGHT_MARGIN
    draw.line([track_left, track_y, track_right, track_y], fill=(235, 235, 235, 155), width=4)

    total = max(clip_end - clip_start, 1e-6)
    colors = [
        (78, 149, 254, 235),
        (94, 207, 125, 235),
        (247, 183, 90, 235),
        (236, 107, 107, 235),
        (185, 127, 247, 235),
        (102, 196, 205, 235),
    ]
    color_by_label: dict[str, tuple[int, int, int, int]] = {}
    for step in steps:
        seg_start = max(step.start, clip_start)
        seg_end = min(step.end, clip_end)
        if seg_end <= seg_start:
            continue
        if step.label not in color_by_label:
            color_by_label[step.label] = colors[len(color_by_label) % len(colors)]
        x0 = track_left + (seg_start - clip_start) / total * (track_right - track_left)
        x1 = track_left + (seg_end - clip_start) / total * (track_right - track_left)
        draw.rectangle(
            [x0, track_y - 13, x1, track_y + 13],
            fill=color_by_label[step.label],
        )

    progress_x = track_left + (current_time - clip_start) / total * (track_right - track_left)
    progress_x = float(np.clip(progress_x, track_left, track_right))
    draw.ellipse([progress_x - 5, track_y - 5, progress_x + 5, track_y + 5], fill=(255, 255, 255, 255))

    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def render_target(
    input_video: Path,
    output_video: Path,
    annotation: dict[str, Any],
    font_path: Path,
) -> int:
    steps = parse_steps(annotation)
    fps, width, height, declared_frames = video_properties(input_video)
    duration = declared_frames / fps if declared_frames > 0 else 0.0
    output_video.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = resolve_ffmpeg_exe()
    decoder = subprocess.Popen(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-i",
            str(input_video),
            "-map",
            "0:v:0",
            "-an",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    encoder = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_video),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert decoder.stdout is not None
    assert encoder.stdin is not None
    frame_bytes = width * height * 3
    frame_idx = 0
    try:
        while True:
            raw_frame = decoder.stdout.read(frame_bytes)
            if not raw_frame:
                break
            if len(raw_frame) != frame_bytes:
                raise RuntimeError(
                    f"ffmpeg returned a partial frame for {input_video}: "
                    f"{len(raw_frame)} of {frame_bytes} bytes"
                )
            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((height, width, 3))
            timestamp = frame_idx / fps
            current_step = active_step_at(steps, timestamp)
            rendered = make_timeline_frame(
                frame,
                steps,
                current_step,
                timestamp,
                0.0,
                declared_frames / fps if declared_frames > 0 else duration,
                font_path,
            )
            encoder.stdin.write(rendered.tobytes())
            frame_idx += 1
        encoder.stdin.close()
        decoder_stdout, decoder_stderr = decoder.communicate()
        encoder_stderr = encoder.stderr.read() if encoder.stderr is not None else b""
        decoder_returncode = decoder.returncode
        encoder_returncode = encoder.wait()
        if decoder_returncode != 0:
            raise RuntimeError(
                decoder_stderr.decode("utf-8", errors="replace").strip()
                or f"ffmpeg decode failed with code {decoder_returncode}"
            )
        if encoder_returncode != 0:
            raise RuntimeError(
                encoder_stderr.decode("utf-8", errors="replace").strip()
                or f"ffmpeg encode failed with code {encoder_returncode}"
            )
    finally:
        if encoder.stdin and not encoder.stdin.closed:
            encoder.stdin.close()
        if decoder.poll() is None:
            decoder.kill()
            decoder.wait()
    if frame_idx <= 0:
        raise RuntimeError(f"ffmpeg decoded no frames from {input_video}")
    return frame_idx


def build_sample(
    source: SourceSample,
    dest_dir: Path,
    font_path: Path,
    pipeline_commit: str,
    generation_scope: str,
) -> dict[str, Any]:
    annotation = read_json(source.annotation_path)
    steps = parse_steps(annotation)
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source.video_path, dest_dir / "input_video.mp4")
    target_frame_count = render_target(
        source.video_path,
        dest_dir / "target_video.mp4",
        annotation,
        font_path,
    )

    covered: list[str] = []
    for step in steps:
        if step.label not in covered:
            covered.append(step.label)

    fps, width, height, num_frames = video_properties(source.video_path)
    if target_frame_count != num_frames:
        raise RuntimeError(
            f"decoded target frame count does not match source metadata for "
            f"{source.source_id}: target={target_frame_count}, source={num_frames}"
        )

    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": dest_dir.name,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        },
        "source": {
            "dataset": "IndEgo",
            "split": source.split,
            "sample_id": source.source_id,
            "uri": source.s3_uri,
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": width,
                "height": height,
                "fps": fps,
                "num_frames": num_frames,
            },
            "target": {
                "file": "target_video.mp4",
                "width": width,
                "height": height,
                "fps": fps,
                "num_frames": num_frames,
            },
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": pipeline_commit,
        },
        "optional": {
            "dataset": "IndEgo",
            "source_video": source.video_path.name,
            "source_annotation": source.annotation_path.name,
            "annotation_format": "VIA temporal segment JSON",
            "covered_step_labels": covered,
            "all_steps": [
                {"start": step.start, "end": step.end, "label": step.label}
                for step in steps
            ],
            "label_render_mode": (
                "top_center_large_bold_white_step_name_without_numeric_prefix; "
                "compact_semi_transparent_black_square_corner_background; "
                "omitted_for_no_annotated_step"
            ),
            "timeline_render_mode": (
                "bottom_56px_rectangular_blocks; exact_duration_proportional_width; "
                "14px_horizontal_margins; 12px_bottom_margin; square_corner_black_panel; "
                "4px_gray_track; white_current_time_playhead; no_text_or_legend; "
                "stable_color_by_step_name"
            ),
            "prompt_spec_version": "0.2.0",
            "generation_scope": generation_scope,
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=dest_dir.name, expected_commit=pipeline_commit, require_1_2=True)
    write_json(dest_dir / "metadata.json", metadata)
    (dest_dir / "prompt.txt").write_text(PROMPT_TEMPLATE + "\n", encoding="utf-8")
    return {
        "sample_id": dest_dir.name,
        "source_sample_id": source.source_id,
        "source_video": source.video_path.name,
        "source_annotation": source.annotation_path.name,
        "frame_count": num_frames,
        "covered_step_labels": covered,
    }


def manifest_entry_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    optional = metadata["optional"]
    source = metadata["source"]
    return {
        "sample_id": metadata["sample_id"],
        "source_sample_id": source["sample_id"],
        "source_video": optional["source_video"],
        "source_annotation": optional["source_annotation"],
        "frame_count": metadata["media"]["input"]["num_frames"],
        "covered_step_labels": optional["covered_step_labels"],
    }


def generate(
    *,
    raw_root: Path,
    output_root: Path,
    num_samples: int,
    pipeline_commit: str,
    overwrite: bool = False,
    candidate_indices: list[int] | None = None,
) -> list[dict[str, Any]]:
    if len(pipeline_commit) != 40 or any(ch not in "0123456789abcdef" for ch in pipeline_commit):
        raise ValueError("pipeline_commit must be a full lowercase SHA")
    sources = discover_sources(raw_root, num_samples, candidate_indices)
    generation_scope = "validation_subset" if candidate_indices is not None else "full"
    font_path = ensure_font(Path(tempfile.gettempdir()) / "tv2v_fonts")
    output_root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for index, source in enumerate(sources, start=1):
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        dest_dir = output_root / sample_id
        if dest_dir.exists() and all((dest_dir / name).is_file() for name in CANONICAL_FILES):
            manifest.append(manifest_entry_from_metadata(read_json(dest_dir / "metadata.json")))
            continue
        if dest_dir.exists() and any(dest_dir.iterdir()) and not overwrite:
            raise ValueError(f"refusing to overwrite existing sample directory: {dest_dir}")
        manifest.append(
            build_sample(
                source,
                dest_dir,
                font_path,
                pipeline_commit,
                generation_scope,
            )
        )
    write_json(output_root / "generation_manifest.json", {"samples": manifest})
    return manifest
