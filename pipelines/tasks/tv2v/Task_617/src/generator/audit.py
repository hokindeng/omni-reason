"""Read-only output and full candidate-population audits for Task_617."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from core.base import FOUR_FILES, resolve_commit, validate_metadata_set

from . import config
from .generator import validate_sample
from .media import require_executable


def scan_candidate_pool(profile_name: str = "formal") -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    candidate_ids: set[str] = set()
    sample_ids: set[str] = set()
    start_times: set[int] = set()
    shift_counts: Counter[int] = Counter()
    style_counts: Counter[str] = Counter()
    for index in range(config.EXPECTED_FULL_SAMPLES):
        candidate = config.candidate_mapping(index)
        candidate_name = config.candidate_id(index)
        sample_name = config.sample_id(index)
        if candidate_name in candidate_ids or sample_name in sample_ids:
            raise ValueError("candidate or sample identity collision")
        if candidate.start_time_seconds in start_times:
            raise ValueError("start-time collision")
        candidate_ids.add(candidate_name)
        sample_ids.add(sample_name)
        start_times.add(candidate.start_time_seconds)
        shift_counts[candidate.shift_minutes] += 1
        style_counts[candidate.style.key] += 1
        candidates.append(
            {
                "candidate_index": index,
                "candidate_id": candidate_name,
                "sample_id": sample_name,
                "start_time_seconds": candidate.start_time_seconds,
                "start_time_hms": config.time_label(candidate.start_time_seconds),
                "target_time_seconds": candidate.target_time_seconds,
                "target_time_hms": config.time_label(candidate.target_time_seconds),
                "shift_minutes": candidate.shift_minutes,
                "style": candidate.style.key,
                "prompt": config.prompt(candidate),
                "configuration_sha256": config.candidate_configuration_sha256(
                    index, profile_name
                ),
                "status": "PASS",
            }
        )
    expected_starts = set(
        range(0, config.SECONDS_PER_CYCLE, config.START_TIME_STEP_SECONDS)
    )
    if start_times != expected_starts:
        raise ValueError("candidate pool does not cover the complete 12-hour cycle")
    expected_per_shift = config.EXPECTED_FULL_SAMPLES // len(config.SHIFT_MINUTES)
    if shift_counts != Counter(
        {shift: expected_per_shift for shift in config.SHIFT_MINUTES}
    ):
        raise ValueError("shift distribution drifted")
    return {
        "schema": "task617-candidate-pool-audit/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "profile": profile_name,
        "candidate_count": len(candidates),
        "unique_start_time_count": len(start_times),
        "start_time_step_seconds": config.START_TIME_STEP_SECONDS,
        "shift_counts": {str(key): shift_counts[key] for key in config.SHIFT_MINUTES},
        "style_counts": dict(sorted(style_counts.items())),
        "gate_b_review_indices": list(config.GATE_B_REVIEW_INDICES),
        "candidates": candidates,
        "status": "PASS",
    }


def audit_dataset(
    output_root: str | Path,
    *,
    repository_root: str | Path,
    candidate_indices: Iterable[int],
    profile_name: str,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    allow_dirty: bool = False,
) -> dict[str, Any]:
    if allow_dirty and profile_name != "preview":
        raise ValueError("dirty-worktree audit is restricted to preview output")
    indices = list(candidate_indices)
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("candidate indices must be non-empty and unique")
    for index in indices:
        config.validate_candidate_index(index)
    output = Path(output_root).resolve()
    commit = resolve_commit(repository_root, allow_dirty=allow_dirty)
    ffmpeg_path = require_executable(ffmpeg)
    ffprobe_path = require_executable(ffprobe)
    samples = [
        validate_sample(
            output / config.sample_id(index),
            candidate_index=index,
            commit=commit,
            profile_name=profile_name,
            ffmpeg=ffmpeg_path,
            ffprobe=ffprobe_path,
        )
        for index in indices
    ]
    metadata = validate_metadata_set(
        [output / config.sample_id(index) / "metadata.json" for index in indices],
        expected_commit=commit,
    )
    return {
        "schema": "task617-output-audit/2",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "commit": commit,
        "profile": profile_name,
        "formal": profile_name == "formal" and not allow_dirty,
        "candidate_indices": indices,
        "sample_count": len(samples),
        "payload_object_count": len(samples) * len(FOUR_FILES),
        "payload_bytes": sum(
            (output / config.sample_id(index) / name).stat().st_size
            for index in indices
            for name in FOUR_FILES
        ),
        "metadata": metadata,
        "samples": samples,
        "status": "PASS",
    }
