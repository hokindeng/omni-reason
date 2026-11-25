"""Canonical sample generation and validation for Task 658."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from core import compute_sample_fingerprint, validate_metadata

from .config import DEFAULT_CONFIG, PipelineConfig
from .render import render_pair
from .source import (
    PipelineError,
    load_candidates,
    materialize_source,
    probe_video,
    sha256_file,
)


CANONICAL_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


@dataclass(frozen=True)
class GenerateOptions:
    raw_root: Path
    output_root: Path
    expected_commit: str
    limit: int | None = None
    sample_indices: tuple[int, ...] = ()
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    formal: bool = False
    candidate_summary: Path | None = None
    fail_fast: bool = False


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PipelineError(f"JSON root must be an object: {path}")
    return value


def _media_item(probe: Mapping[str, Any], role: str) -> dict[str, Any]:
    return {
        "file": f"{role}_video.mp4",
        "width": probe["width"],
        "height": probe["height"],
        "fps": probe["fps"],
        "num_frames": probe["num_frames"],
    }


def _metadata(
    candidate: Mapping[str, Any],
    input_probe: Mapping[str, Any],
    target_probe: Mapping[str, Any],
    commit: str,
    config: PipelineConfig,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate["sample_id"],
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        },
        "source": {
            "dataset": config.source_dataset,
            "split": config.source_split,
            "sample_id": candidate["video_id"],
            "uri": f"{config.raw_s3_prefix}{candidate['archive']}",
        },
        "media": {
            "input": _media_item(input_probe, "input"),
            "target": _media_item(target_probe, "target"),
        },
        "pipeline": {
            "name": "temporal_focus_breathing_correction_pipeline",
            "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": {
            "archive_member": candidate["member"],
            "source_video_sha256": candidate["source_video_sha256"],
            "source_start_frame": candidate["source_start_frame"],
            "source_end_frame_exclusive": candidate[
                "source_end_frame_exclusive"
            ],
            "breathing_amplitude_percent": candidate[
                "breathing_amplitude_percent"
            ],
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
        metadata
    )
    validate_metadata(
        metadata,
        sample_id=candidate["sample_id"],
        expected_commit=commit,
        require_1_2=True,
    )
    return metadata


def _validate_probe(
    probe: Mapping[str, Any],
    candidate: Mapping[str, Any],
    config: PipelineConfig,
) -> None:
    if (
        probe["width"] != candidate["output_width"]
        or probe["height"] != candidate["output_height"]
        or abs(float(probe["fps"]) - config.fps) > 1e-6
        or probe["num_frames"] != config.window_frames
        or probe["codec"] != "h264"
        or probe["pixel_format"] != config.video_pixel_format
        or probe["audio_stream_count"] != 0
        or probe["stream_count"] != 1
    ):
        raise PipelineError("sample video media contract differs")


def _decode_frame(
    path: Path,
    frame_index: int,
    *,
    width: int,
    height: int,
    ffmpeg: str,
) -> bytes:
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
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
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    expected = width * height * 3
    if len(result.stdout) != expected:
        raise PipelineError(
            f"decoded frame has {len(result.stdout)} bytes; expected {expected}"
        )
    return result.stdout


def _mae(left: bytes, right: bytes) -> float:
    if len(left) != len(right) or not left:
        raise PipelineError("frame payloads cannot be compared")
    return sum(abs(a - b) for a, b in zip(left, right)) / len(left)


def validate_sample(
    path: Path,
    candidate: Mapping[str, Any],
    *,
    expected_commit: str,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    deep: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    if not path.is_dir() or {item.name for item in path.iterdir()} != set(
        CANONICAL_FILES
    ):
        raise PipelineError(
            f"sample does not contain exactly four canonical files: {path}"
        )
    if any(
        not (path / name).is_file() or (path / name).stat().st_size <= 0
        for name in CANONICAL_FILES
    ):
        raise PipelineError(f"sample contains missing/empty payload: {path}")
    prompt = (path / "prompt.txt").read_text(encoding="utf-8")
    if prompt != candidate["prompt"] or prompt.endswith("\n"):
        raise PipelineError("sample Prompt bytes differ")
    metadata = _load_object(path / "metadata.json")
    validate_metadata(
        metadata,
        sample_id=candidate["sample_id"],
        expected_commit=expected_commit,
        require_1_2=True,
    )
    input_probe = probe_video(path / "input_video.mp4", ffprobe)
    target_probe = probe_video(path / "target_video.mp4", ffprobe)
    _validate_probe(input_probe, candidate, config)
    _validate_probe(target_probe, candidate, config)
    if metadata != _metadata(
        candidate, input_probe, target_probe, expected_commit, config
    ):
        raise PipelineError("sample Metadata differs from deterministic construction")
    if (path / "input_video.mp4").read_bytes() == (
        path / "target_video.mp4"
    ).read_bytes():
        raise PipelineError("focus-breathing Input is byte-identical to Target")

    result: dict[str, Any] = {
        "sample_id": candidate["sample_id"],
        "candidate_index": candidate["candidate_index"],
        "amplitude_percent": candidate["breathing_amplitude_percent"],
        "input_bytes": input_probe["size_bytes"],
        "target_bytes": target_probe["size_bytes"],
        "result": "PASS",
    }
    if deep:
        width = int(candidate["output_width"])
        height = int(candidate["output_height"])
        first = 0
        peak = config.window_frames // 2
        last = config.window_frames - 1
        maes: dict[str, float] = {}
        for label, index in (("first", first), ("peak", peak), ("last", last)):
            input_frame = _decode_frame(
                path / "input_video.mp4",
                index,
                width=width,
                height=height,
                ffmpeg=ffmpeg,
            )
            target_frame = _decode_frame(
                path / "target_video.mp4",
                index,
                width=width,
                height=height,
                ffmpeg=ffmpeg,
            )
            maes[label] = _mae(input_frame, target_frame)
        if (
            not math.isfinite(sum(maes.values()))
            or maes["first"] <= 1.0
            or maes["last"] <= 1.0
            or maes["peak"] >= min(maes["first"], maes["last"])
        ):
            raise PipelineError(
                "decoded media does not show wide-tight-wide breathing relative to "
                f"the fixed Target: {maes}"
            )
        result["input_target_frame_mae"] = {
            key: round(value, 6) for key, value in maes.items()
        }
        result["breathing_trajectory_check"] = "PASS"
    return result


def _select(
    rows: list[dict[str, Any]],
    *,
    limit: int | None,
    sample_indices: Sequence[int],
) -> list[dict[str, Any]]:
    if limit is not None and sample_indices:
        raise PipelineError("--num-samples and --sample-index are mutually exclusive")
    if limit is not None:
        if limit <= 0:
            raise PipelineError("--num-samples must be positive")
        return rows[:limit]
    if sample_indices:
        if (
            len(set(sample_indices)) != len(sample_indices)
            or min(sample_indices) < 0
            or max(sample_indices) >= len(rows)
        ):
            raise PipelineError("--sample-index values must be unique and in range")
        return [rows[index] for index in sample_indices]
    return rows


def _write_metadata(path: Path, metadata: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _generate_one(
    candidate: Mapping[str, Any],
    options: GenerateOptions,
    config: PipelineConfig,
) -> tuple[str, dict[str, Any]]:
    destination = options.output_root / str(candidate["sample_id"])
    if destination.exists():
        return "skipped", validate_sample(
            destination,
            candidate,
            expected_commit=options.expected_commit,
            ffmpeg=options.ffmpeg,
            ffprobe=options.ffprobe,
            deep=options.formal,
            config=config,
        )
    options.output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{candidate['sample_id']}.", dir=options.output_root
    ) as temp_text:
        temp_root = Path(temp_text)
        source = materialize_source(
            candidate,
            options.raw_root,
            temp_root / "source.mp4",
        )
        if sha256_file(source) != candidate["source_video_sha256"]:
            raise PipelineError("source video hash differs from candidate inventory")
        sample_root = temp_root / str(candidate["sample_id"])
        sample_root.mkdir()
        render_pair(
            source,
            sample_root / "input_video.mp4",
            sample_root / "target_video.mp4",
            candidate,
            ffmpeg=options.ffmpeg,
            config=config,
        )
        (sample_root / "prompt.txt").write_text(
            str(candidate["prompt"]), encoding="utf-8"
        )
        input_probe = probe_video(sample_root / "input_video.mp4", options.ffprobe)
        target_probe = probe_video(sample_root / "target_video.mp4", options.ffprobe)
        _write_metadata(
            sample_root / "metadata.json",
            _metadata(
                candidate,
                input_probe,
                target_probe,
                options.expected_commit,
                config,
            ),
        )
        report = validate_sample(
            sample_root,
            candidate,
            expected_commit=options.expected_commit,
            ffmpeg=options.ffmpeg,
            ffprobe=options.ffprobe,
            deep=True,
            config=config,
        )
        try:
            os.replace(sample_root, destination)
        except OSError as exc:
            raise PipelineError(f"cannot install completed sample: {destination}") from exc
        return "created", report


def generate_dataset(
    candidate_inventory: Path,
    options: GenerateOptions,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    rows = load_candidates(
        candidate_inventory,
        options.candidate_summary,
        require_full=options.formal,
        config=config,
    )
    selected = _select(
        rows, limit=options.limit, sample_indices=options.sample_indices
    )
    created = 0
    skipped = 0
    rejected: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    for candidate in selected:
        try:
            state, report = _generate_one(candidate, options, config)
            created += state == "created"
            skipped += state == "skipped"
            reports.append(report)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            rejected.append(
                {"sample_id": candidate["sample_id"], "reason": str(exc)}
            )
            if options.fail_fast:
                raise
    return {
        "schema_version": "task-658-generation-report/1",
        "task_id": config.task_id,
        "expected_commit": options.expected_commit,
        "formal": options.formal,
        "full_candidate_count": len(rows),
        "selected_indices": [row["candidate_index"] for row in selected],
        "selected": len(selected),
        "created": created,
        "skipped": skipped,
        "rejected": len(rejected),
        "rejections": rejected,
        "samples": reports,
    }
