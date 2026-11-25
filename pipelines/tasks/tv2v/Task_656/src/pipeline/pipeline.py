"""Deterministic Inter4K radial chromatic-aberration restoration pairs."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from core.base import TaskSample, validate_sample, write_sample

from .config import (
    DEGRADATION_STRATA,
    FPS,
    FRAME_COUNT,
    MIN_MEAN_EDGE_DIFFERENCE,
    MIN_PERIPHERAL_EDGE_DIFFERENCE,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    SOURCE_REVISION,
    TASK_ID,
    TASK_NAME,
)


def source_inventory(source_dir: Path) -> list[Path]:
    suffixes = {".mp4", ".mov", ".mkv", ".avi"}
    files = [path for path in source_dir.rglob("*") if path.is_file() and path.suffix.lower() in suffixes]
    return sorted(files, key=lambda path: path.relative_to(source_dir).as_posix().encode("utf-8"))


def inventory_records(source_dir: Path, files: list[Path]) -> list[dict[str, Any]]:
    return [{"member": path.relative_to(source_dir).as_posix(), "bytes": path.stat().st_size} for path in files]


def inventory_digest(records: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _selected_ordinals(count: int, num_samples: int | None, ordinals: list[int] | None) -> list[int]:
    selected = ordinals if ordinals is not None else list(range(min(count, num_samples if num_samples is not None else count)))
    if len(selected) != len(set(selected)) or any(value < 0 or value >= count for value in selected):
        raise ValueError("candidate ordinals must be unique and in range")
    return selected


def _decode_normalized(source: Path) -> list[np.ndarray]:
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(source),
        "-vf", f"fps={FPS},scale=960:-2",
        "-frames:v", str(FRAME_COUNT), "-an", "-f", "image2pipe", "-vcodec", "png", "-",
    ]
    data = subprocess.check_output(command)
    frames: list[np.ndarray] = []
    position = 0
    signature = b"\x89PNG\r\n\x1a\n"
    while position < len(data):
        start = data.find(signature, position)
        if start < 0:
            break
        end_marker = data.find(b"IEND", start)
        if end_marker < 0:
            break
        end = end_marker + 8
        frame = cv2.imdecode(np.frombuffer(data[start:end], dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"could not decode normalized frame from {source}")
        frames.append(frame)
        position = end
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"source has only {len(frames)} normalized frames: {source}")
    return frames


def _radial_map(height: int, width: int, coefficient: float) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.indices((height, width), dtype=np.float32)
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    radius = max(cx, cy, 1.0)
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius
    r2 = dx * dx + dy * dy
    scale = 1.0 + coefficient * r2
    return (cx + (xx - cx) * scale).astype(np.float32), (cy + (yy - cy) * scale).astype(np.float32)


def _apply_aberration(frames: list[np.ndarray], red_coefficient: float, blue_coefficient: float) -> list[np.ndarray]:
    height, width = frames[0].shape[:2]
    red_x, red_y = _radial_map(height, width, red_coefficient)
    blue_x, blue_y = _radial_map(height, width, blue_coefficient)
    result: list[np.ndarray] = []
    for frame in frames:
        blue, green, red = cv2.split(frame)
        warped_red = cv2.remap(red, red_x, red_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        warped_blue = cv2.remap(blue, blue_x, blue_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        result.append(cv2.merge((warped_blue, green, warped_red)))
    return result


def _quality_metrics(frames: list[np.ndarray]) -> dict[str, float]:
    gray = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32) for frame in frames]
    steps = np.array([np.mean(np.abs(gray[index] - gray[index - 1])) for index in range(1, len(gray))])
    return {"max_luma_frame_step": float(steps.max(initial=0.0)), "p95_luma_frame_step": float(np.percentile(steps, 95))}


def _difference_metrics(clean: list[np.ndarray], degraded: list[np.ndarray]) -> dict[str, float]:
    differences = [float(np.mean(np.abs(left.astype(np.float32) - right.astype(np.float32)))) for left, right in zip(clean, degraded)]
    edge_scores: list[float] = []
    peripheral_edge_scores: list[float] = []
    for left, right in zip(clean[::15], degraded[::15]):
        edges = cv2.Canny(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), 80, 160) > 0
        if np.any(edges):
            absolute_difference = np.abs(left.astype(np.float32) - right.astype(np.float32))
            edge_scores.append(float(np.mean(absolute_difference[edges])))
            height, width = edges.shape
            yy, xx = np.indices((height, width), dtype=np.float32)
            cx = (width - 1) / 2.0
            cy = (height - 1) / 2.0
            normalized_radius = np.sqrt(((xx - cx) / max(cx, 1.0)) ** 2 + ((yy - cy) / max(cy, 1.0)) ** 2)
            peripheral_edges = edges & (normalized_radius >= 0.55)
            if np.any(peripheral_edges):
                peripheral_edge_scores.append(float(np.mean(absolute_difference[peripheral_edges])))
    return {
        "mean_abs_difference": float(np.mean(differences)),
        "mean_edge_difference": float(np.mean(edge_scores or [0.0])),
        "mean_peripheral_edge_difference": float(np.mean(peripheral_edge_scores or [0.0])),
    }


def _encode(frames: list[np.ndarray], output: Path) -> None:
    height, width = frames[0].shape[:2]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
        "-frames:v", str(FRAME_COUNT), "-an", "-c:v", "libx264", "-preset", "medium",
        "-crf", "15", "-pix_fmt", "yuv420p", "-threads", "1", "-g", str(FRAME_COUNT),
        "-keyint_min", str(FRAME_COUNT), "-sc_threshold", "0", "-movflags", "+faststart",
        "-video_track_timescale", "90000", "-map_metadata", "-1", str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise subprocess.CalledProcessError(process.returncode, command)


def generate(source_dir: Path, output_root: Path, commit: str, num_samples: int | None = None, ordinals: list[int] | None = None, inventory_json: Path | None = None) -> dict[str, Any]:
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("pipeline commit must be a full lowercase SHA")
    files = source_inventory(source_dir)
    if not files:
        raise ValueError("no Inter4K video sources found")
    records = inventory_records(source_dir, files)
    digest = inventory_digest(records)
    if inventory_json:
        inventory_json.parent.mkdir(parents=True, exist_ok=True)
        inventory_json.write_text(json.dumps(records, sort_keys=True, separators=(",", ":")))
    selected = _selected_ordinals(len(files), num_samples, ordinals)
    written = skipped = 0
    rejected: list[dict[str, Any]] = []
    for ordinal in selected:
        source = files[ordinal]
        member = source.relative_to(source_dir).as_posix()
        stratum = DEGRADATION_STRATA[ordinal % len(DEGRADATION_STRATA)]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        try:
            clean = _decode_normalized(source)
            quality = _quality_metrics(clean)
            if quality["max_luma_frame_step"] > 75.0:
                raise ValueError(f"likely hard cut: {quality}")
            degraded = _apply_aberration(clean, float(stratum["red_coefficient"]), float(stratum["blue_coefficient"]))
            difference = _difference_metrics(clean, degraded)
            if difference["mean_edge_difference"] < MIN_MEAN_EDGE_DIFFERENCE:
                raise ValueError(f"injection is too weak: {difference}")
            if difference["mean_peripheral_edge_difference"] < MIN_PERIPHERAL_EDGE_DIFFERENCE:
                raise ValueError(f"peripheral fringing is too weak: {difference}")
            with tempfile.TemporaryDirectory(prefix="task656-") as temporary_name:
                temporary = Path(temporary_name)
                _encode(degraded, temporary / "input_video.mp4")
                _encode(clean, temporary / "target_video.mp4")
                sample = TaskSample(
                    sample_id=sample_id,
                    input_video=temporary / "input_video.mp4",
                    target_video=temporary / "target_video.mp4",
                    prompt=PROMPT,
                    task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    source={"dataset": "Inter4K", "split": "public", "sample_id": member, "uri": RAW_PREFIX + "Inter4K.zip#" + member},
                    pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                    optional={
                        "source_member": member,
                        "source_revision": SOURCE_REVISION,
                        "source_frame_start": 0,
                        "source_frame_count": FRAME_COUNT,
                        "normalized_fps": FPS,
                        "degradation_stratum": stratum["name"],
                        "red_coefficient": stratum["red_coefficient"],
                        "blue_coefficient": stratum["blue_coefficient"],
                        **quality,
                        **difference,
                    },
                )
                status, destination = write_sample(sample, output_root)
                validate_sample(destination, commit)
                written += int(status == "written")
                skipped += int(status != "written")
        except (ValueError, subprocess.CalledProcessError) as error:
            rejected.append({"ordinal": ordinal, "member": member, "reason": str(error)})
    return {"candidate_count": len(files), "source_inventory_sha256": digest, "selected_count": len(selected), "written": written, "skipped": skipped, "rejected": rejected}
