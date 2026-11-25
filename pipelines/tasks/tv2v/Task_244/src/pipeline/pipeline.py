"""Deterministic FaceForensics++ video-to-overlay sample generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from core.base import (
    SampleExistsError,
    TaskSample,
    media_info,
    sample_fingerprint,
    temporary_directory,
    validate_sample,
    write_sample,
)

from .config import (
    METHOD_LABELS,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT_TEMPLATE,
    RAW_URI_PREFIX,
    SOURCE_DATASET,
    TASK_ID,
    TASK_NAME,
)
from .render import RenderStats, normalize_input_video, render_overlay
from .source import Candidate


def select_candidates(
    candidates: Sequence[Candidate],
    *,
    num_samples: int | None = None,
    sample_indices: Sequence[int] = (),
) -> list[Candidate]:
    """Select deterministic first-N or exact canonical zero-based positions."""

    if num_samples is not None and sample_indices:
        raise ValueError("--num-samples and --sample-index are mutually exclusive")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        return list(candidates[:num_samples])
    if sample_indices:
        if any(index < 0 for index in sample_indices):
            raise ValueError("--sample-index must be non-negative")
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError("--sample-index values must be unique")
        by_index = {candidate.index: candidate for candidate in candidates}
        missing = sorted(set(sample_indices) - set(by_index))
        if missing:
            raise ValueError(
                f"requested canonical sample indices are absent from Raw: {missing}"
            )
        return [by_index[index] for index in sorted(sample_indices)]
    return list(candidates)


def _prompt(candidate: Candidate) -> str:
    return PROMPT_TEMPLATE.format(method=METHOD_LABELS[candidate.method])


def _stable_optional(candidate: Candidate, stats: RenderStats) -> dict[str, Any]:
    return {
        "manipulation_method": candidate.method,
        "target_original_video_id": candidate.target_original_id,
        "source_original_video_id": candidate.source_original_id,
        "official_mask_uri": f"{RAW_URI_PREFIX}/{candidate.mask_relative_path}",
        "official_mask_nonempty_frame_count": stats.nonempty_mask_frames,
        "official_mask_empty_frame_count": stats.empty_mask_frames,
        "official_mask_coverage_mean": round(stats.mask_coverage_mean, 12),
        "official_mask_coverage_max": round(stats.mask_coverage_max, 12),
    }


def _media_record(info: dict[str, Any], *, filename: str) -> dict[str, Any]:
    return {
        "file": filename,
        "width": int(info["width"]),
        "height": int(info["height"]),
        "fps": round(float(info["fps"]), 6),
        "num_frames": int(info["num_frames"]),
    }


def _metadata(
    candidate: Candidate,
    *,
    commit: str,
    input_info: dict[str, Any],
    target_info: dict[str, Any],
    stats: RenderStats,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        },
        "source": {
            "dataset": SOURCE_DATASET,
            "split": candidate.split,
            "sample_id": candidate.source_sample_id,
            "uri": f"{RAW_URI_PREFIX}/{candidate.video_relative_path}",
        },
        "media": {
            "input": _media_record(input_info, filename="input_video.mp4"),
            "target": _media_record(target_info, filename="target_video.mp4"),
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": _stable_optional(candidate, stats),
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
    return metadata


def _validate_relationship(
    input_info: dict[str, Any], target_info: dict[str, Any], *, sample_id: str
) -> None:
    for key in ("width", "height", "num_frames"):
        if input_info[key] != target_info[key]:
            raise ValueError(f"{sample_id}: input/target {key} differs")
    if abs(float(input_info["fps"]) - float(target_info["fps"])) > 0.01:
        raise ValueError(f"{sample_id}: input/target FPS differs")


def _verify_existing(
    candidate: Candidate, output_directory: Path, *, commit: str
) -> dict[str, Any]:
    measured = validate_sample(
        output_directory,
        expected_sample_id=candidate.sample_id,
        expected_commit=commit,
    )
    metadata = json.loads(
        (output_directory / "metadata.json").read_text(encoding="utf-8")
    )
    expected = {
        "manipulation_method": candidate.method,
        "target_original_video_id": candidate.target_original_id,
        "source_original_video_id": candidate.source_original_id,
        "official_mask_uri": f"{RAW_URI_PREFIX}/{candidate.mask_relative_path}",
    }
    for key, value in expected.items():
        if metadata["optional"].get(key) != value:
            raise SampleExistsError(
                f"existing {candidate.sample_id} has different {key}"
            )
    if metadata["source"] != {
        "dataset": SOURCE_DATASET,
        "split": candidate.split,
        "sample_id": candidate.source_sample_id,
        "uri": f"{RAW_URI_PREFIX}/{candidate.video_relative_path}",
    }:
        raise SampleExistsError(
            f"existing {candidate.sample_id} has different source identity"
        )
    if (output_directory / "prompt.txt").read_text(encoding="utf-8").strip() != _prompt(candidate):
        raise SampleExistsError(f"existing {candidate.sample_id} has different Prompt")
    _validate_relationship(
        measured["input"], measured["target"], sample_id=candidate.sample_id
    )
    return {
        "sample_id": candidate.sample_id,
        "candidate_index": candidate.index,
        "source_sample_id": candidate.source_sample_id,
        "split": candidate.split,
        "method": candidate.method,
        "state": "verified-existing",
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "frame_count": measured["input"]["num_frames"],
        "empty_mask_frames": metadata["optional"][
            "official_mask_empty_frame_count"
        ],
    }


def generate_candidate(
    candidate: Candidate, *, output_root: Path, commit: str
) -> dict[str, Any]:
    """Generate or strictly verify one canonical sample without overwrite."""

    output_directory = Path(output_root) / candidate.sample_id
    if output_directory.exists():
        return _verify_existing(candidate, output_directory, commit=commit)

    with temporary_directory(prefix=f"task244-{candidate.index:04d}-") as temp:
        input_path = Path(temp) / "input_video.mp4"
        target_path = Path(temp) / "target_video.mp4"
        normalized_frames = normalize_input_video(candidate.video_path, input_path)
        stats = render_overlay(
            candidate.video_path,
            candidate.mask_path,
            target_path,
            method_label=METHOD_LABELS[candidate.method],
        )
        input_info = media_info(input_path)
        target_info = media_info(target_path)
        _validate_relationship(
            input_info, target_info, sample_id=candidate.sample_id
        )
        if stats.frame_count != input_info["num_frames"]:
            raise ValueError(
                f"{candidate.sample_id}: renderer/media frame counts differ"
            )
        if normalized_frames != input_info["num_frames"]:
            raise ValueError(
                f"{candidate.sample_id}: Input normalizer/media frame counts differ"
            )
        metadata = _metadata(
            candidate,
            commit=commit,
            input_info=input_info,
            target_info=target_info,
            stats=stats,
        )
        write_sample(
            TaskSample(
                prompt=_prompt(candidate),
                input_video=input_path,
                target_video=target_path,
                metadata=metadata,
            ),
            output_directory,
        )
    return {
        "sample_id": candidate.sample_id,
        "candidate_index": candidate.index,
        "source_sample_id": candidate.source_sample_id,
        "split": candidate.split,
        "method": candidate.method,
        "state": "generated",
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "frame_count": stats.frame_count,
        "empty_mask_frames": stats.empty_mask_frames,
    }
