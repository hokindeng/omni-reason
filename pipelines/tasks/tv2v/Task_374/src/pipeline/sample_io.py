"""Canonical four-file sample creation, QC, and atomic local publication."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.base import compute_sample_fingerprint, validate_metadata
from core.geometry_gate_a import (
    BORDER,
    HEADER_HEIGHT,
    HEIGHT,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PALETTE,
    PANEL_SIZE,
    WIDTH,
)

from .catalog import Candidate
from .config import DEFAULT_CONFIG, PipelineConfig
from .render import RenderStats
from .sources import InvalidSourceError


CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_video(path: Path) -> dict[str, Any]:
    executable = shutil.which("ffprobe")
    if executable is None:
        raise RuntimeError("ffprobe is required by Task 374 Hard QC")
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-show_streams",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    document = json.loads(result.stdout)
    videos = [row for row in document["streams"] if row.get("codec_type") == "video"]
    audios = [row for row in document["streams"] if row.get("codec_type") == "audio"]
    if len(videos) != 1 or audios:
        raise InvalidSourceError("sample media must contain one video stream and no audio")
    stream = videos[0]
    frames = document.get("frames", [])
    pts = [float(row["best_effort_timestamp_time"]) for row in frames]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(Fraction(stream["avg_frame_rate"])),
        "num_frames": int(stream["nb_frames"]),
        "codec_name": stream.get("codec_name"),
        "pix_fmt": stream.get("pix_fmt"),
        "pts": pts,
    }


def decode_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise InvalidSourceError(f"cannot decode video: {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames


def _check_pts(probe: dict[str, Any], *, config: PipelineConfig) -> None:
    pts = probe["pts"]
    if len(pts) != config.clip_frames or any(b <= a for a, b in zip(pts, pts[1:])):
        raise InvalidSourceError("PTS are incomplete or non-monotonic")
    expected = np.arange(config.clip_frames, dtype=np.float64) / config.fps
    if float(np.max(np.abs(np.asarray(pts) - expected))) > 1e-6:
        raise InvalidSourceError("PTS do not match the frozen 10 FPS timeline")


def _check_target_palette(frames: list[np.ndarray], *, config: PipelineConfig) -> dict[str, Any]:
    colors = np.asarray(list(PALETTE.values()), dtype=np.int16)
    max_distance = 0
    counts = {name: 0 for name in PALETTE}
    for frame_index, frame in enumerate(frames):
        panels = (
            frame[
                HEADER_HEIGHT + BORDER : HEADER_HEIGHT + BORDER + HEIGHT,
                BORDER : BORDER + WIDTH,
            ],
            frame[
                HEADER_HEIGHT + BORDER : HEADER_HEIGHT + BORDER + HEIGHT,
                PANEL_SIZE + BORDER : PANEL_SIZE + BORDER + WIDTH,
            ],
        )
        for panel in panels:
            flat = panel.reshape(-1, 3).astype(np.int16)
            distances = np.max(np.abs(flat[:, None, :] - colors[None, :, :]), axis=2)
            nearest = np.argmin(distances, axis=1)
            minimum = distances[np.arange(len(flat)), nearest]
            max_distance = max(max_distance, int(minimum.max()))
            if np.any(minimum > config.decoded_palette_tolerance):
                raise InvalidSourceError("target palette exceeds frozen decode tolerance")
            for index, name in enumerate(PALETTE):
                counts[name] += int(np.count_nonzero(nearest == index))
        if frame_index == 0:
            expected = np.asarray(PALETTE["NO_PREDECESSOR"], dtype=np.uint8)
            if any(not np.all(panel == expected) for panel in panels):
                raise InvalidSourceError("frame 0 is not exact NO_PREDECESSOR")
    return {"max_channel_error": max_distance, "decoded_class_pixel_counts": counts}


def build_metadata(
    candidate: Candidate,
    stats: RenderStats,
    *,
    commit: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": config.task_id, "name": config.task_name, "modality": config.modality},
        "source": {
            "dataset": config.source_dataset,
            "split": candidate.split,
            "sample_id": (
                f"{candidate.source_identity}#frames="
                f"{candidate.start_frame:06d}..{candidate.end_frame:06d}"
            ),
            "uri": candidate.source_uri(config),
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": config.width,
                "height": config.height,
                "fps": config.fps,
                "num_frames": config.clip_frames,
            },
            "target": {
                "file": "target_video.mp4",
                "width": config.output_width,
                "height": config.output_height,
                "fps": config.fps,
                "num_frames": config.clip_frames,
            },
        },
        "pipeline": {
            "name": config.pipeline_name,
            "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": {"candidate_index": candidate.candidate_index, **stats.optional_dict(candidate)},
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def write_control_files(
    directory: Path,
    metadata: dict[str, Any],
    *,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> None:
    (directory / "prompt.txt").write_bytes((config.prompt + "\n").encode("utf-8"))
    (directory / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def validate_sample(
    directory: str | Path,
    *,
    expected_candidate: Candidate,
    expected_commit: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    path = Path(directory)
    observed = {item.name for item in path.iterdir() if item.is_file()}
    if observed != CANONICAL_FILES:
        raise InvalidSourceError("sample must contain exactly four canonical files")
    if any((path / name).stat().st_size <= 0 for name in CANONICAL_FILES):
        raise InvalidSourceError("sample contains an empty canonical file")
    if (path / "prompt.txt").read_bytes() != (config.prompt + "\n").encode("utf-8"):
        raise InvalidSourceError("Prompt bytes differ from the frozen template")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    optional = metadata["optional"]
    if (
        optional.get("candidate_index"),
        optional.get("primary_source_identity"),
        optional.get("effective_source_identity"),
        optional.get("start_frame"),
        optional.get("end_frame"),
    ) != (
        expected_candidate.candidate_index,
        expected_candidate.primary_identity,
        expected_candidate.source_identity,
        expected_candidate.start_frame,
        expected_candidate.end_frame,
    ):
        raise InvalidSourceError("sample identity/window binding drift")

    input_probe = probe_video(path / "input_video.mp4")
    target_probe = probe_video(path / "target_video.mp4")
    if (
        input_probe["width"], input_probe["height"], input_probe["fps"], input_probe["num_frames"],
        input_probe["codec_name"], input_probe["pix_fmt"],
    ) != (640, 640, 10.0, 40, "h264", "yuv444p"):
        raise InvalidSourceError(f"input media contract mismatch: {input_probe}")
    if (
        target_probe["width"], target_probe["height"], target_probe["fps"], target_probe["num_frames"],
        target_probe["codec_name"], target_probe["pix_fmt"],
    ) != (OUTPUT_WIDTH, OUTPUT_HEIGHT, 10.0, 40, "h264", "yuv444p"):
        raise InvalidSourceError(f"target media contract mismatch: {target_probe}")
    _check_pts(input_probe, config=config)
    _check_pts(target_probe, config=config)
    input_frames = decode_frames(path / "input_video.mp4")
    target_frames = decode_frames(path / "target_video.mp4")
    if len(input_frames) != 40 or len(target_frames) != 40:
        raise InvalidSourceError("complete media decode did not return 40 frames")
    if any(frame.shape != (640, 640, 3) for frame in input_frames):
        raise InvalidSourceError("input decode includes unintended resize/crop")
    if any(frame.shape != (OUTPUT_HEIGHT, OUTPUT_WIDTH, 3) for frame in target_frames):
        raise InvalidSourceError("target decode includes unintended resize/crop")
    palette = _check_target_palette(target_frames, config=config)
    return {
        "metadata": metadata,
        "media": {"input": input_probe, "target": target_probe},
        "palette": palette,
        "digests": {
            name: sha256_file(path / name)
            for name in sorted(CANONICAL_FILES)
        },
    }


def atomic_publish_local(temporary: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite existing sample: {destination}")
    os.replace(temporary, destination)


def temporary_sample_directory(output_root: Path, sample_id: str) -> tempfile.TemporaryDirectory[str]:
    output_root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(
        prefix=f".{sample_id}.", suffix=".tmp", dir=output_root
    )
