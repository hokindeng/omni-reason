"""Read-only dataset audit for existing Task_662 samples."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from . import config
from .contract import resolve_commit
from .generator import validate_sample
from .media import require_executable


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
        raise ValueError("--allow-dirty is restricted to preview audits")
    indices = list(candidate_indices)
    if not indices or indices != sorted(set(indices)):
        raise ValueError("candidate indices must be non-empty, unique, and ascending")
    commit = resolve_commit(repository_root, allow_dirty=allow_dirty)
    root = Path(output_root).resolve()
    executable_ffmpeg = require_executable(ffmpeg)
    executable_ffprobe = require_executable(ffprobe)
    samples = [
        validate_sample(
            root / config.sample_id(index),
            candidate_index=index,
            commit=commit,
            profile_name=profile_name,
            ffmpeg=executable_ffmpeg,
            ffprobe=executable_ffprobe,
        )
        for index in indices
    ]
    expected_names = {config.sample_id(index) for index in indices}
    observed_names = {item.name for item in root.iterdir() if item.is_dir()}
    if observed_names != expected_names:
        raise ValueError("output root contains missing or unexpected sample directories")
    return {
        "schema": "task662-audit/1",
        "task_id": config.TASK_ID,
        "commit": commit,
        "profile": profile_name,
        "sample_count": len(samples),
        "defect_counts": dict(sorted(Counter(item["defect"] for item in samples).items())),
        "scenario_counts": dict(sorted(Counter(item["scenario"] for item in samples).items())),
        "samples": samples,
        "status": "PASS",
    }
