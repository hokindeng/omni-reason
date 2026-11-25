"""End-to-end Task 329 four-file generator."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from core import TaskSample, write_sample

from .config import (
    ARCHIVES, EXPECTED_CANDIDATES, OUTPUT_FRAMES, OUTPUT_HEIGHT,
    OUTPUT_WIDTH, PIPELINE_NAME, PIPELINE_VERSION, PROMPT, RAW_S3_URI,
    SOURCE_DATASET, SOURCE_REVISION, TASK_ID, TASK_NAME,
)
from .motion import extract_position_series, friction_level
from .sources import (
    Candidate, discover_candidates, extract_candidate, find_numeric, read_json,
    select_ordinals,
)
from .video import render_pair, write_video


def _coefficient(candidate: Candidate, extracted: dict[str, Path]) -> float:
    if candidate.friction_coefficient is not None:
        return candidate.friction_coefficient
    return find_numeric(read_json(extracted["meta"]), ("obj_friction", "object_friction"))


def _source(candidate: Candidate) -> dict[str, str]:
    return {
        "dataset": SOURCE_DATASET,
        "split": candidate.archive.split,
        "sample_id": candidate.source_key,
        "uri": f"{RAW_S3_URI}{candidate.archive.filename}#{candidate.members['rgb']}",
    }


def _optional(
    candidate: Candidate, coefficient: float, level: str, diagnostics: dict[str, Any]
) -> dict[str, Any]:
    return {
        "source_revision": SOURCE_REVISION,
        "archive_filename": candidate.archive.filename,
        "archive_sha256": candidate.archive.sha256,
        "source_members": dict(candidate.members),
        "friction_coefficient": coefficient,
        "friction_level": level,
        "historical_real_label_field": (
            "gt_restitution_contains_friction_coefficient"
            if candidate.archive.kind == "real" else None
        ),
        "source_kind": candidate.archive.kind,
        "frame_selection": "uniform_complete_clip_round_half_to_even",
        "output_frames": OUTPUT_FRAMES,
        "output_fps": diagnostics["output_fps_requested"],
        "output_size": [OUTPUT_WIDTH, OUTPUT_HEIGHT],
        **diagnostics,
    }


def generate(
    raw_root: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
    verify_hashes: bool = True,
) -> dict[str, object]:
    candidates = discover_candidates(raw_root, verify_hashes=verify_hashes)
    selected = select_ordinals(len(candidates), ordinals, num_samples)
    written = 0
    skipped = 0
    for ordinal in selected:
        candidate = candidates[ordinal]
        sample_id = f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
        with tempfile.TemporaryDirectory(prefix="task329-") as temporary:
            temporary_root = Path(temporary)
            extracted = extract_candidate(candidate, raw_root, temporary_root / "source")
            coefficient = _coefficient(candidate, extracted)
            level = friction_level(coefficient)
            positions = (
                extract_position_series(read_json(extracted["pos"]))
                if candidate.archive.kind == "synthetic" else None
            )
            input_frames, target_frames, diagnostics = render_pair(
                extracted["rgb"], extracted["red2"], coefficient, level, positions
            )
            input_path = temporary_root / "input_video.mp4"
            target_path = temporary_root / "target_video.mp4"
            output_fps = float(diagnostics["output_fps_requested"])
            write_video(input_path, input_frames, output_fps)
            write_video(target_path, target_frames, output_fps)
            status, _ = write_sample(
                TaskSample(
                    sample_id=sample_id,
                    input_video=input_path,
                    target_video=target_path,
                    prompt=PROMPT,
                    task={"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                    source=_source(candidate),
                    pipeline={"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
                    optional=_optional(candidate, coefficient, level, diagnostics),
                ),
                output_root,
            )
        if status == "written":
            written += 1
        else:
            skipped += 1
    return {
        "candidate_count": EXPECTED_CANDIDATES,
        "selected": len(selected),
        "written": written,
        "skipped": skipped,
        "archive_count": len(ARCHIVES),
    }
