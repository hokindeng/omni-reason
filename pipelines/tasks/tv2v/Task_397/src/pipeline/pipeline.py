from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from core.base import TaskSample, file_sha256, validate_sample, write_sample
from PIL import Image, ImageDraw, ImageFont

from src.pipeline.config import (
    CAMERA_ORDER,
    CLIP_SECONDS,
    EXPECTED_CANDIDATES,
    EXPECTED_SOURCE_BYTES,
    EXPECTED_SOURCE_FILES,
    PANEL_HEIGHT_RATIO,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    SOURCE_REPOSITORY,
    SOURCE_REVISION,
    SOURCE_ROSTER_SHA256,
    START_SECONDS,
    STATE_ORDER,
    TASK_ID,
    TASK_NAME,
)

STEM_RE = re.compile(
    r"^(?P<subject>[0-9]+)_(?P<camera>FullHDwebcam|IriunWebcam|USBVideo)_"
    r"(?P<state>before|after)$"
)


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    subject_code: str
    camera: str
    state: str
    stem: str
    video_path: str
    ppg_path: str
    video_bytes: int
    ppg_bytes: int
    source_video_sha256: str | None
    source_video_blob_id: str | None
    source_ppg_blob_id: str | None


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: Fraction


def _source_stem(path: str) -> str:
    name = Path(path).name
    for suffix in (".avi", ".txt"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    raise ValueError(f"unsupported source filename: {path}")


def load_source_roster(path: Path) -> list[Candidate]:
    if file_sha256(path) != SOURCE_ROSTER_SHA256:
        raise ValueError("source roster SHA-256 differs from frozen identity")
    payload = json.loads(path.read_text(encoding="utf-8"))
    source = payload.get("source", {})
    if source.get("repository") != SOURCE_REPOSITORY:
        raise ValueError("source roster repository differs")
    if source.get("revision") != SOURCE_REVISION:
        raise ValueError("source roster revision differs")
    files = payload.get("files")
    if not isinstance(files, list) or len(files) != EXPECTED_SOURCE_FILES:
        raise ValueError("source roster file count differs")
    if sum(int(item["bytes"]) for item in files) != EXPECTED_SOURCE_BYTES:
        raise ValueError("source roster byte count differs")

    videos: dict[str, dict[str, Any]] = {}
    ppgs: dict[str, dict[str, Any]] = {}
    for item in files:
        source_path = str(item["path"])
        stem = _source_stem(source_path)
        if source_path.startswith("video/"):
            if stem in videos:
                raise ValueError(f"duplicate video stem: {stem}")
            videos[stem] = item
        elif source_path.startswith("ppg_sync/"):
            if stem in ppgs:
                raise ValueError(f"duplicate PPG stem: {stem}")
            ppgs[stem] = item
        else:
            raise ValueError(f"unexpected selected source path: {source_path}")
    if set(videos) != set(ppgs):
        raise ValueError("video and frame-synchronized PPG stem sets differ")
    if len(videos) != EXPECTED_CANDIDATES:
        raise ValueError("candidate count differs")

    parsed: list[tuple[tuple[int, int, int], str, re.Match[str]]] = []
    for stem in videos:
        match = STEM_RE.fullmatch(stem)
        if match is None:
            raise ValueError(f"non-canonical MCD-rPPG stem: {stem}")
        key = (
            int(match.group("subject")),
            STATE_ORDER.index(match.group("state")),
            CAMERA_ORDER.index(match.group("camera")),
        )
        parsed.append((key, stem, match))
    parsed.sort(key=lambda item: item[0])

    candidates: list[Candidate] = []
    for ordinal, (_, stem, match) in enumerate(parsed):
        video = videos[stem]
        ppg = ppgs[stem]
        candidates.append(
            Candidate(
                ordinal=ordinal,
                subject_code=match.group("subject"),
                camera=match.group("camera"),
                state=match.group("state"),
                stem=stem,
                video_path=str(video["path"]),
                ppg_path=str(ppg["path"]),
                video_bytes=int(video["bytes"]),
                ppg_bytes=int(ppg["bytes"]),
                source_video_sha256=video.get("source_sha256"),
                source_video_blob_id=video.get("source_blob_id"),
                source_ppg_blob_id=ppg.get("source_blob_id"),
            )
        )
    return candidates


def load_raw_inventory(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "task397-raw-inventory/1":
        raise ValueError("Raw inventory schema differs")
    if payload.get("source_roster_sha256") != SOURCE_ROSTER_SHA256:
        raise ValueError("Raw inventory source roster differs")
    if int(payload.get("file_count", -1)) != EXPECTED_SOURCE_FILES:
        raise ValueError("Raw inventory file count differs")
    if int(payload.get("total_bytes", -1)) != EXPECTED_SOURCE_BYTES:
        raise ValueError("Raw inventory byte count differs")
    files = payload.get("files")
    if not isinstance(files, list) or len(files) != EXPECTED_SOURCE_FILES:
        raise ValueError("Raw inventory payload count differs")
    by_path: dict[str, dict[str, Any]] = {}
    for item in files:
        relative = str(item["path"])
        digest = str(item["sha256"])
        if relative in by_path:
            raise ValueError(f"duplicate Raw inventory path: {relative}")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"invalid Raw SHA-256: {relative}")
        by_path[relative] = item
    return by_path


def select_ordinals(
    candidate_count: int,
    ordinals: Iterable[int] | None,
    num_samples: int | None,
) -> list[int]:
    if ordinals is not None:
        values = list(ordinals)
        if len(values) != len(set(values)):
            raise ValueError("duplicate selected ordinal")
    elif num_samples is not None:
        values = list(range(num_samples))
    else:
        values = list(range(candidate_count))
    if any(value < 0 or value >= candidate_count for value in values):
        raise ValueError("selected ordinal is out of range")
    return values


def source_video_info(path: Path) -> VideoInfo:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected exactly one source video stream: {path}")
    stream = streams[0]
    fps = Fraction(stream["avg_frame_rate"])
    width = int(stream["width"])
    height = int(stream["height"])
    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"invalid source video metadata: {path}")
    if width % 2 or height % 2:
        raise ValueError("source dimensions must be even for yuv420p")
    return VideoInfo(width=width, height=height, fps=fps)


def read_ppg(path: Path) -> list[float]:
    values: list[float] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        fields = line.split()
        if not fields:
            continue
        try:
            value = float(fields[0])
        except ValueError as error:
            raise ValueError(f"invalid PPG value at line {line_number}") from error
        if not math.isfinite(value):
            raise ValueError(f"non-finite PPG value at line {line_number}")
        values.append(value)
    if not values:
        raise ValueError(f"empty frame-synchronized PPG: {path}")
    return values


def _ffmpeg_executable() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_source_window(
    path: Path,
    info: VideoInfo,
    start_frame: int,
    frame_count: int,
) -> list[bytes]:
    stop_frame = start_frame + frame_count - 1
    frame_bytes = info.width * info.height * 3
    command = [
        _ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vf",
        f"select=between(n\\,{start_frame}\\,{stop_frame})",
        "-vsync",
        "0",
        "-frames:v",
        str(frame_count),
        "-an",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    result = subprocess.run(command, check=True, capture_output=True)
    expected = frame_bytes * frame_count
    if len(result.stdout) != expected:
        raise ValueError(
            f"decoded window byte count differs: {len(result.stdout)} != {expected}"
        )
    return [
        result.stdout[index : index + frame_bytes]
        for index in range(0, expected, frame_bytes)
    ]


def percentile(values: list[float], percent: float) -> float:
    if not values:
        raise ValueError("percentile requires non-empty values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percent / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def trace_scale(values: list[float]) -> tuple[float, float]:
    low = percentile(values, 5.0)
    high = percentile(values, 95.0)
    if high - low < 1e-9:
        low = min(values)
        high = max(values)
    if high - low < 1e-9:
        low -= 0.5
        high += 0.5
    return low, high


def _panel_height(source_height: int) -> int:
    panel_height = max(120, round(source_height * PANEL_HEIGHT_RATIO))
    if (source_height + panel_height) % 2:
        panel_height += 1
    return panel_height


def _panel_base(
    source: Image.Image,
    panel_height: int,
    label: str,
) -> Image.Image:
    width, source_height = source.size
    canvas = Image.new("RGB", (width, source_height + panel_height), (8, 12, 18))
    canvas.paste(source, (0, 0))
    draw = ImageDraw.Draw(canvas)
    panel_top = source_height
    draw.rectangle(
        (0, panel_top, width - 1, canvas.height - 1),
        fill=(8, 12, 18),
        outline=(56, 76, 88),
        width=2,
    )
    graph_top = panel_top + 36
    graph_bottom = canvas.height - 16
    for fraction in (0.25, 0.5, 0.75):
        x = round(16 + fraction * (width - 32))
        draw.line((x, graph_top, x, graph_bottom), fill=(28, 42, 50), width=1)
    for fraction in (0.25, 0.5, 0.75):
        y = round(graph_top + fraction * (graph_bottom - graph_top))
        draw.line((16, y, width - 16, y), fill=(28, 42, 50), width=1)
    font = ImageFont.load_default(size=max(12, width // 46))
    draw.text((16, panel_top + 10), label, fill=(150, 170, 180), font=font)
    return canvas


def render_canvas_frames(
    source_frames: list[bytes],
    width: int,
    height: int,
    ppg_window: list[float],
) -> tuple[list[bytes], list[bytes], dict[str, Any]]:
    if len(source_frames) != len(ppg_window) or not source_frames:
        raise ValueError(
            "source-frame and PPG-window counts must match and be non-empty"
        )
    panel_height = _panel_height(height)
    canvas_height = height + panel_height
    low, high = trace_scale(ppg_window)
    graph_left = 16
    graph_right = width - 16
    graph_top = height + 36
    graph_bottom = canvas_height - 16

    def point(index: int) -> tuple[int, int]:
        x_fraction = index / max(1, len(ppg_window) - 1)
        clipped = min(high, max(low, ppg_window[index]))
        y_fraction = (clipped - low) / (high - low)
        x = round(graph_left + x_fraction * (graph_right - graph_left))
        y = round(graph_bottom - y_fraction * (graph_bottom - graph_top))
        return x, y

    full_points = [point(index) for index in range(len(ppg_window))]
    input_frames: list[bytes] = []
    target_frames: list[bytes] = []
    source_digest = hashlib.sha256()
    input_digest = hashlib.sha256()
    target_digest = hashlib.sha256()
    expected_source_bytes = width * height * 3
    for frame_index, source_bytes in enumerate(source_frames):
        if len(source_bytes) != expected_source_bytes:
            raise ValueError("source RGB frame byte count differs")
        source_digest.update(source_bytes)
        source = Image.frombytes("RGB", (width, height), source_bytes)
        input_image = _panel_base(source, panel_height, "PPG TRACE AREA | INPUT")
        target_image = _panel_base(
            source,
            panel_height,
            f"GROUND-TRUTH PPG | FRAME {frame_index + 1}/{len(source_frames)}",
        )
        draw = ImageDraw.Draw(target_image)
        if len(full_points) >= 2:
            draw.line(full_points, fill=(62, 86, 96), width=2)
        active_points = full_points[: frame_index + 1]
        if len(active_points) >= 2:
            draw.line(active_points, fill=(0, 226, 255), width=3)
        cursor_x, cursor_y = full_points[frame_index]
        draw.line(
            (cursor_x, graph_top, cursor_x, graph_bottom),
            fill=(235, 245, 250),
            width=2,
        )
        draw.ellipse(
            (cursor_x - 4, cursor_y - 4, cursor_x + 4, cursor_y + 4),
            fill=(255, 255, 255),
            outline=(0, 226, 255),
            width=2,
        )
        input_bytes = input_image.tobytes()
        target_bytes = target_image.tobytes()
        source_region_size = width * height * 3
        if input_bytes[:source_region_size] != source_bytes:
            raise ValueError("Input face-video region changed before encoding")
        if target_bytes[:source_region_size] != source_bytes:
            raise ValueError("Target face-video region changed before encoding")
        input_digest.update(input_bytes)
        target_digest.update(target_bytes)
        input_frames.append(input_bytes)
        target_frames.append(target_bytes)
    if input_digest.digest() == target_digest.digest():
        raise ValueError("rendered Input and Target are identical")
    return (
        input_frames,
        target_frames,
        {
            "source_region_rgb_sha256": source_digest.hexdigest(),
            "input_rgb_sha256": input_digest.hexdigest(),
            "target_rgb_sha256": target_digest.hexdigest(),
            "source_height": height,
            "panel_height": panel_height,
            "canvas_height": canvas_height,
            "trace_scale_low": low,
            "trace_scale_high": high,
            "preencode_source_region_preserved": True,
        },
    )


def encode_video(
    frames: list[bytes],
    width: int,
    height: int,
    fps: Fraction,
    output: Path,
) -> None:
    if not frames:
        raise ValueError("cannot encode an empty video")
    command = [
        _ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{fps.numerator}/{fps.denominator}",
        "-i",
        "-",
        "-frames:v",
        str(len(frames)),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-g",
        str(len(frames)),
        "-keyint_min",
        str(len(frames)),
        "-sc_threshold",
        "0",
        "-movflags",
        "+faststart",
        "-video_track_timescale",
        "90000",
        "-map_metadata",
        "-1",
        str(output),
    ]
    subprocess.run(command, input=b"".join(frames), check=True)


def _validate_local_source(
    raw_root: Path,
    candidate: Candidate,
    raw_by_path: dict[str, dict[str, Any]],
) -> tuple[Path, Path, str, str]:
    video = raw_root / candidate.video_path
    ppg = raw_root / candidate.ppg_path
    for relative, expected_bytes, path in (
        (candidate.video_path, candidate.video_bytes, video),
        (candidate.ppg_path, candidate.ppg_bytes, ppg),
    ):
        if not path.is_file():
            raise ValueError(f"Raw source file is missing: {relative}")
        if path.stat().st_size != expected_bytes:
            raise ValueError(f"Raw source byte count differs: {relative}")
        record = raw_by_path.get(relative)
        if record is None:
            raise ValueError(f"Raw inventory entry is missing: {relative}")
        if int(record["bytes"]) != expected_bytes:
            raise ValueError(f"Raw inventory byte count differs: {relative}")
    video_sha256 = file_sha256(video)
    ppg_sha256 = file_sha256(ppg)
    if video_sha256 != raw_by_path[candidate.video_path]["sha256"]:
        raise ValueError(f"Raw video SHA-256 differs: {candidate.video_path}")
    if ppg_sha256 != raw_by_path[candidate.ppg_path]["sha256"]:
        raise ValueError(f"Raw PPG SHA-256 differs: {candidate.ppg_path}")
    if candidate.source_video_sha256 and video_sha256 != candidate.source_video_sha256:
        raise ValueError(
            f"video differs from publisher LFS SHA-256: {candidate.video_path}"
        )
    return video, ppg, video_sha256, ppg_sha256


def _ppg_window_digest(values: list[float]) -> str:
    canonical = "\n".join(format(value, ".17g") for value in values) + "\n"
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def generate(
    raw_root: Path,
    source_roster: Path,
    raw_inventory: Path | None,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    verify_raw: bool = True,
) -> dict[str, Any]:
    candidates = load_source_roster(source_roster)
    selected = select_ordinals(len(candidates), ordinals, num_samples)
    if not selected:
        raise ValueError("at least one candidate is required")
    if verify_raw:
        if raw_inventory is None:
            raise ValueError("formal generation requires --raw-inventory")
        raw_by_path = load_raw_inventory(raw_inventory)
    else:
        raw_by_path = {}
        for ordinal in selected:
            candidate = candidates[ordinal]
            for relative in (candidate.video_path, candidate.ppg_path):
                local = raw_root / relative
                if not local.is_file():
                    raise ValueError(f"smoke-test source file is missing: {relative}")
                raw_by_path[relative] = {
                    "path": relative,
                    "bytes": local.stat().st_size,
                    "sha256": file_sha256(local),
                }

    written = 0
    skipped = 0
    sample_records: list[dict[str, Any]] = []
    for ordinal in selected:
        candidate = candidates[ordinal]
        video, ppg_path, video_sha256, ppg_sha256 = _validate_local_source(
            raw_root, candidate, raw_by_path
        )
        info = source_video_info(video)
        start_frame = round(float(info.fps) * START_SECONDS)
        frame_count = round(float(info.fps) * CLIP_SECONDS)
        if frame_count <= 1:
            raise ValueError("selected clip must contain at least two frames")
        ppg_values = read_ppg(ppg_path)
        stop_frame = start_frame + frame_count
        if stop_frame > len(ppg_values):
            raise ValueError(
                f"PPG annotation is shorter than selected window: {candidate.stem}"
            )
        ppg_window = ppg_values[start_frame:stop_frame]
        low, high = trace_scale(ppg_window)
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        task = {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}
        source = {
            "dataset": "MCD-rPPG",
            "split": "all",
            "sample_id": candidate.stem,
            "uri": f"{RAW_PREFIX}/{candidate.video_path}",
        }
        optional = {
            "source_repository": SOURCE_REPOSITORY,
            "source_revision": SOURCE_REVISION,
            "source_roster_sha256": SOURCE_ROSTER_SHA256,
            "source_video_path": candidate.video_path,
            "source_ppg_path": candidate.ppg_path,
            "source_video_sha256": video_sha256,
            "source_ppg_sha256": ppg_sha256,
            "subject_code": candidate.subject_code,
            "camera": candidate.camera,
            "state": candidate.state,
            "source_fps_fraction": f"{info.fps.numerator}/{info.fps.denominator}",
            "source_width": info.width,
            "source_height": info.height,
            "source_start_frame": start_frame,
            "source_stop_frame_exclusive": stop_frame,
            "clip_frame_count": frame_count,
            "source_ppg_row_count": len(ppg_values),
            "ppg_window_sha256": _ppg_window_digest(ppg_window),
            "trace_scale_percentiles": [5.0, 95.0],
            "trace_scale_low": low,
            "trace_scale_high": high,
            "renderer": "task397-facepulse-panel-v0.1.0",
            "annotation_source": "native frame-synchronized finger PPG",
            "target_generated_by_model": False,
            "excluded_health_fields": True,
        }
        pipeline = {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        }
        destination = output_root / sample_id
        if destination.exists():
            status, validated = write_sample(
                TaskSample(
                    sample_id=sample_id,
                    input_video=Path("unused-input"),
                    target_video=Path("unused-target"),
                    prompt=PROMPT,
                    task=task,
                    source=source,
                    pipeline=pipeline,
                    optional=optional,
                ),
                output_root,
            )
            validate_sample(validated, commit, sample_id)
            if status != "skipped":
                raise ValueError("existing sample was not safely skipped")
            skipped += 1
        else:
            source_frames = decode_source_window(video, info, start_frame, frame_count)
            input_frames, target_frames, render_diagnostics = render_canvas_frames(
                source_frames, info.width, info.height, ppg_window
            )
            expected_canvas_height = info.height + _panel_height(info.height)
            if render_diagnostics["canvas_height"] != expected_canvas_height:
                raise ValueError("renderer canvas height differs")
            with tempfile.TemporaryDirectory(prefix="task397-") as temporary_name:
                temporary = Path(temporary_name)
                input_video = temporary / "input_video.mp4"
                target_video = temporary / "target_video.mp4"
                encode_video(
                    input_frames,
                    info.width,
                    expected_canvas_height,
                    info.fps,
                    input_video,
                )
                encode_video(
                    target_frames,
                    info.width,
                    expected_canvas_height,
                    info.fps,
                    target_video,
                )
                status, validated = write_sample(
                    TaskSample(
                        sample_id=sample_id,
                        input_video=input_video,
                        target_video=target_video,
                        prompt=PROMPT,
                        task=task,
                        source=source,
                        pipeline=pipeline,
                        optional=optional,
                    ),
                    output_root,
                )
                validate_sample(validated, commit, sample_id)
                if status != "written":
                    raise ValueError("new sample was not written")
                written += 1
        sample_records.append(
            {
                "ordinal": ordinal,
                "sample_id": sample_id,
                "source_stem": candidate.stem,
            }
        )
    return {
        "candidate_count": len(candidates),
        "selected_ordinals": selected,
        "selected_count": len(selected),
        "written": written,
        "skipped": skipped,
        "samples": sample_records,
    }
