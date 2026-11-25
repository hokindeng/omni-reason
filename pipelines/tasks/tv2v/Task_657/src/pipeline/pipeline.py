"""Deterministic BVI-DVC delayed-frame echo restoration pairs."""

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
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
)


def source_inventory(source_dir: Path) -> list[Path]:
    suffixes = {".mp4", ".mov", ".mkv", ".avi", ".y4m"}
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
        "-vf", f"fps={FPS},scale=trunc(iw/2)*2:trunc(ih/2)*2",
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


def _apply_echo(frames: list[np.ndarray], delays: tuple[int, ...], weights: tuple[float, ...]) -> list[np.ndarray]:
    if len(delays) != len(weights) or not delays or any(delay <= 0 for delay in delays):
        raise ValueError("echo delays and weights must be non-empty and aligned")
    if sum(weights) >= 0.65 or any(weight <= 0 for weight in weights):
        raise ValueError("echo weights are invalid")
    current_weight = 1.0 - sum(weights)
    result: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        mixed = frame.astype(np.float32) * current_weight
        for delay, weight in zip(delays, weights):
            mixed += frames[max(0, index - delay)].astype(np.float32) * weight
        result.append(np.clip(mixed, 0, 255).astype(np.uint8))
    return result


def _quality_metrics(frames: list[np.ndarray]) -> dict[str, float]:
    gray = [cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32) for frame in frames]
    steps = np.array([np.mean(np.abs(gray[index] - gray[index - 1])) for index in range(1, len(gray))])
    return {
        "mean_motion_step": float(np.mean(steps)),
        "p95_motion_step": float(np.percentile(steps, 95)),
        "max_motion_step": float(steps.max(initial=0.0)),
    }


def _difference_metrics(clean: list[np.ndarray], degraded: list[np.ndarray]) -> dict[str, float]:
    differences = [float(np.mean(np.abs(left.astype(np.float32) - right.astype(np.float32)))) for left, right in zip(clean, degraded)]
    return {"mean_abs_echo_difference": float(np.mean(differences)), "p95_abs_echo_difference": float(np.percentile(differences, 95))}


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
        raise ValueError("no BVI-DVC video sources found")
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
            if quality["max_motion_step"] > 75.0:
                raise ValueError(f"likely hard cut: {quality}")
            if quality["mean_motion_step"] < 0.7:
                raise ValueError(f"source motion is too weak for an echo task: {quality}")
            delays = tuple(int(value) for value in stratum["delays"])
            weights = tuple(float(value) for value in stratum["weights"])
            degraded = _apply_echo(clean, delays, weights)
            difference = _difference_metrics(clean, degraded)
            if difference["p95_abs_echo_difference"] < 2.0:
                raise ValueError(f"injection is too weak: {difference}")
            with tempfile.TemporaryDirectory(prefix="task657-") as temporary_name:
                temporary = Path(temporary_name)
                _encode(degraded, temporary / "input_video.mp4")
                _encode(clean, temporary / "target_video.mp4")
                sample = TaskSample(
                    sample_id=sample_id,
                    input_video=temporary / "input_video.mp4",
                    target_video=temporary / "target_video.mp4",
                    prompt=PROMPT,
                    task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    source={"dataset": "BVI-DVC", "split": "part-1", "sample_id": member, "uri": RAW_PREFIX + "BVI-DVC-Part1.zip#" + member},
                    pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                    optional={
                        "source_member": member,
                        "source_frame_start": 0,
                        "source_frame_count": FRAME_COUNT,
                        "normalized_fps": FPS,
                        "degradation_stratum": stratum["name"],
                        "echo_delays_frames": list(delays),
                        "echo_weights": list(weights),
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
