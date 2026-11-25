"""Deterministic Charades analog head-switching noise pair construction."""

from __future__ import annotations

import hashlib
import json
import math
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
    SOURCE_ARCHIVE,
    TASK_ID,
    TASK_NAME,
)


def source_inventory(source_dir: Path) -> list[Path]:
    files = [path for path in source_dir.rglob("*.mp4") if path.is_file()]
    return sorted(files, key=lambda path: path.relative_to(source_dir).as_posix().encode("utf-8"))


def inventory_records(source_dir: Path, files: list[Path]) -> list[dict[str, Any]]:
    return [
        {"member": path.relative_to(source_dir).as_posix(), "bytes": path.stat().st_size}
        for path in files
    ]


def inventory_digest(records: list[dict[str, Any]]) -> str:
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _load_inventory(source_dir: Path, source_inventory_json: Path | None) -> tuple[list[Path], list[dict[str, Any]]]:
    if source_inventory_json is None:
        files = source_inventory(source_dir)
        return files, inventory_records(source_dir, files)
    raw = json.loads(source_inventory_json.read_text())
    if not isinstance(raw, list) or not raw:
        raise ValueError("source inventory must be a non-empty JSON list")
    records: list[dict[str, Any]] = []
    previous: bytes | None = None
    for item in raw:
        if not isinstance(item, dict) or set(item) != {"bytes", "crc32", "member"}:
            raise ValueError("source inventory rows require exactly bytes, crc32, and member")
        member = item["member"]
        if not isinstance(member, str) or not member.lower().endswith(".mp4") or member.startswith("/") or ".." in Path(member).parts:
            raise ValueError(f"invalid source member: {member!r}")
        encoded = member.encode("utf-8")
        if previous is not None and encoded <= previous:
            raise ValueError("source inventory must be strictly sorted by UTF-8 member path")
        if not isinstance(item["bytes"], int) or item["bytes"] <= 0 or not isinstance(item["crc32"], int):
            raise ValueError(f"invalid source inventory facts for {member}")
        records.append({"bytes": item["bytes"], "crc32": item["crc32"], "member": member})
        previous = encoded
    return [source_dir / record["member"] for record in records], records


def _selected_ordinals(
    count: int, num_samples: int | None, ordinals: list[int] | None
) -> list[int]:
    selected = (
        ordinals
        if ordinals is not None
        else list(range(min(count, num_samples if num_samples is not None else count)))
    )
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


def _source_quality(frames: list[np.ndarray]) -> dict[str, float]:
    gray = [
        cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 48)).astype(np.float32)
        for frame in frames
    ]
    frame_steps = np.array(
        [np.mean(np.abs(gray[index] - gray[index - 1])) for index in range(1, len(gray))]
    )
    return {
        "max_luma_frame_step": float(frame_steps.max(initial=0.0)),
        "mean_luma": float(np.mean(gray)),
        "luma_stddev": float(np.std(gray)),
    }


def _apply_head_switching_noise(
    frames: list[np.ndarray],
    band_fraction: float,
    max_shift: int,
    noise_sigma: float,
    seed: int,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    output: list[np.ndarray] = []
    for frame_index, frame in enumerate(frames):
        height, width = frame.shape[:2]
        band_height = max(8, int(round(height * band_fraction)))
        band_start = height - band_height
        degraded = frame.copy()
        phase = 2.0 * math.pi * frame_index / 11.0 + (seed % 997) / 997.0
        for row in range(band_start, height):
            relative = (row - band_start) / max(1, band_height - 1)
            envelope = math.sin(math.pi * relative) ** 0.65
            shift = int(round(max_shift * envelope * math.sin(phase + relative * 8.0)))
            degraded[row] = np.roll(frame[row], shift, axis=0)

        band = degraded[band_start:].astype(np.float32)
        line_noise = rng.normal(0.0, noise_sigma, size=(band_height, 1, 1)).astype(np.float32)
        pixel_noise = rng.normal(0.0, noise_sigma * 0.35, size=band.shape).astype(np.float32)
        chroma_bias = np.array(
            [3.0 * math.sin(phase), 0.0, -3.0 * math.sin(phase)], dtype=np.float32
        ).reshape(1, 1, 3)
        band = np.clip(band + line_noise + pixel_noise + chroma_bias, 0, 255)
        degraded[band_start:] = band.astype(np.uint8)

        switch_row = min(height - 1, band_start + int((0.18 + 0.07 * math.sin(phase)) * band_height))
        degraded[max(band_start, switch_row - 1) : min(height, switch_row + 2)] = np.clip(
            degraded[max(band_start, switch_row - 1) : min(height, switch_row + 2)].astype(np.int16)
            + 24,
            0,
            255,
        ).astype(np.uint8)
        output.append(degraded)
    return output


def _encode(frames: list[np.ndarray], output: Path) -> None:
    height, width = frames[0].shape[:2]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", str(FPS), "-i", "-", "-frames:v", str(FRAME_COUNT), "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p",
        "-threads", "1", "-g", str(FRAME_COUNT), "-keyint_min", str(FRAME_COUNT),
        "-sc_threshold", "0", "-movflags", "+faststart", "-video_track_timescale", "90000",
        "-map_metadata", "-1", str(output),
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


def _difference_metrics(clean: list[np.ndarray], degraded: list[np.ndarray], band_fraction: float) -> dict[str, float]:
    height = clean[0].shape[0]
    band_start = height - max(8, int(round(height * band_fraction)))
    band_differences = []
    upper_differences = []
    for target, source in zip(clean, degraded):
        delta = np.abs(target.astype(np.float32) - source.astype(np.float32))
        band_differences.append(float(delta[band_start:].mean()))
        upper_differences.append(float(delta[:band_start].mean()))
    return {
        "mean_band_abs_difference": float(np.mean(band_differences)),
        "max_band_abs_difference": float(np.max(band_differences)),
        "mean_upper_abs_difference": float(np.mean(upper_differences)),
    }


def _decode_encoded(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"encoded output has {len(frames)} frames instead of {FRAME_COUNT}: {path}")
    return frames


def generate(
    source_dir: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    inventory_json: Path | None = None,
    source_inventory_json: Path | None = None,
) -> dict[str, Any]:
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise ValueError("pipeline commit must be a full lowercase SHA")
    files, records = _load_inventory(source_dir, source_inventory_json)
    if not files:
        raise ValueError("no Charades MP4 sources found")
    digest = inventory_digest(records)
    if inventory_json:
        inventory_json.parent.mkdir(parents=True, exist_ok=True)
        inventory_json.write_text(json.dumps(records, sort_keys=True, separators=(",", ":")))
    selected = _selected_ordinals(len(files), num_samples, ordinals)
    written = skipped = 0
    rejected: list[dict[str, Any]] = []
    for ordinal in selected:
        source = files[ordinal]
        record = records[ordinal]
        member = source.relative_to(source_dir).as_posix()
        stratum = DEGRADATION_STRATA[ordinal % len(DEGRADATION_STRATA)]
        seed = int(hashlib.sha256(member.encode()).hexdigest()[:16], 16)
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        try:
            if not source.is_file() or source.stat().st_size != int(record["bytes"]):
                raise ValueError(f"source is missing or differs from sealed inventory: {member}")
            clean = _decode_normalized(source)
            quality = _source_quality(clean)
            if quality["max_luma_frame_step"] > 78.0:
                raise ValueError(f"apparent hard cut exceeds threshold: {quality}")
            if quality["mean_luma"] < 8.0 or quality["luma_stddev"] < 4.0:
                raise ValueError(f"source is too dark or visually empty: {quality}")
            degraded = _apply_head_switching_noise(
                clean,
                float(stratum["band_fraction"]),
                int(stratum["max_shift"]),
                float(stratum["noise_sigma"]),
                seed,
            )
            metrics = _difference_metrics(clean, degraded, float(stratum["band_fraction"]))
            if metrics["mean_band_abs_difference"] < 5.0:
                raise ValueError("synthetic head-switching noise is not visible enough")
            if metrics["mean_upper_abs_difference"] != 0.0:
                raise ValueError("degradation changed pixels outside the bottom switching band")
            with tempfile.TemporaryDirectory(prefix="task266-") as temporary_name:
                temporary = Path(temporary_name)
                _encode(degraded, temporary / "input_video.mp4")
                _encode(clean, temporary / "target_video.mp4")
                encoded_metrics = _difference_metrics(
                    _decode_encoded(temporary / "target_video.mp4"),
                    _decode_encoded(temporary / "input_video.mp4"),
                    float(stratum["band_fraction"]),
                )
                if encoded_metrics["mean_band_abs_difference"] < 5.0:
                    raise ValueError("encoded head-switching noise is not visible enough")
                if encoded_metrics["mean_upper_abs_difference"] > 2.5:
                    raise ValueError("encoded upper-region drift exceeds audit threshold")
                sample = TaskSample(
                    sample_id=sample_id,
                    input_video=temporary / "input_video.mp4",
                    target_video=temporary / "target_video.mp4",
                    prompt=PROMPT,
                    task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    source={
                        "dataset": "Charades_v1_480",
                        "split": "unspecified",
                        "sample_id": member,
                        "uri": RAW_PREFIX + SOURCE_ARCHIVE + "#" + member,
                    },
                    pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                    optional={
                        "source_member": member,
                        "source_frame_start": 0,
                        "source_frame_count": FRAME_COUNT,
                        "normalized_fps": FPS,
                        "degradation_stratum": stratum["name"],
                        "band_fraction": stratum["band_fraction"],
                        "maximum_horizontal_shift_pixels": stratum["max_shift"],
                        "noise_sigma": stratum["noise_sigma"],
                        "degradation_seed": seed,
                    },
                )
                status, destination = write_sample(sample, output_root)
                validate_sample(destination, commit)
                if status == "written":
                    written += 1
                else:
                    skipped += 1
        except (ValueError, subprocess.CalledProcessError) as error:
            rejected.append({"ordinal": ordinal, "member": member, "reason": str(error)})
    return {
        "candidate_count": len(files),
        "source_inventory_sha256": digest,
        "selected_count": len(selected),
        "written": written,
        "skipped": skipped,
        "rejected": rejected,
    }
