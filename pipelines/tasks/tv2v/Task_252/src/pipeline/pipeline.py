"""Task 252 deterministic scene-to-scene pipeline."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from core import TaskSample, validate_sample, write_sample

from .config import (
    PIPELINE_VERSION,
    PROMPT,
    PROMPT_BYTES,
    RAW_S3_PREFIX,
    TASK,
    TASK_ID,
    TASK_NAME,
    WAYMO_RELEASE,
)
from .inventory import Candidate, inventory_digest, load_inventory, verify_local_source
from .media import render_scene_pair
from .waymo_reader import analyze_segment

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def sample_id(ordinal: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def source_record(candidate: Candidate) -> dict[str, str]:
    return {
        "dataset": f"Waymo Open Dataset Perception v{WAYMO_RELEASE}",
        "split": candidate.split,
        "sample_id": candidate.segment_id,
        "uri": RAW_S3_PREFIX + candidate.relative_path,
    }


def _existing_sample_is_valid(
    output_root: Path, candidate: Candidate, commit: str
) -> bool:
    directory = output_root / sample_id(candidate.ordinal)
    if not directory.exists():
        return False
    metadata = validate_sample(directory, commit)
    if metadata["task"] != TASK or metadata["source"] != source_record(candidate):
        raise ValueError(f"existing sample identity collision: {directory.name}")
    if (directory / "prompt.txt").read_bytes() != PROMPT_BYTES:
        raise ValueError(f"existing sample Prompt collision: {directory.name}")
    return True


def _selected_candidates(
    candidates: list[Candidate],
    num_samples: int | None,
    ordinals: Iterable[int] | None,
) -> list[Candidate]:
    if num_samples is not None and num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    if num_samples is not None and ordinals is not None:
        raise ValueError("num_samples and ordinals are mutually exclusive")
    if ordinals is None:
        return candidates[:num_samples] if num_samples is not None else candidates
    selected: list[Candidate] = []
    seen: set[int] = set()
    for ordinal in ordinals:
        if ordinal in seen or ordinal < 0 or ordinal >= len(candidates):
            raise ValueError(f"invalid or duplicate candidate ordinal: {ordinal}")
        seen.add(ordinal)
        selected.append(candidates[ordinal])
    return selected


def _generate_candidate(
    work: tuple[Candidate, Path, Path, str, bool],
) -> dict[str, Any]:
    candidate, raw_root, output_root, commit, verify_raw = work
    identifier = sample_id(candidate.ordinal)
    if _existing_sample_is_valid(output_root, candidate, commit):
        return {"sample_id": identifier, "status": "skipped"}
    raw_path = (
        verify_local_source(candidate, raw_root)
        if verify_raw
        else candidate.local_path(raw_root)
    )
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    analysis = analyze_segment(raw_path)
    if analysis.context_name != candidate.segment_id:
        raise ValueError("TFRecord context does not match frozen source inventory")
    with tempfile.TemporaryDirectory(prefix=f"task252-{candidate.ordinal:09d}-") as temp:
        temp_root = Path(temp)
        input_video = temp_root / "input_video.mp4"
        target_video = temp_root / "target_video.mp4"
        render_audit = render_scene_pair(raw_path, analysis, input_video, target_video)
        optional = {
            "source_window": {
                "first_frame": 0,
                "last_frame": analysis.frame_count - 1,
                "first_timestamp_micros": analysis.first_timestamp_micros,
                "last_timestamp_micros": analysis.last_timestamp_micros,
            },
            "annotation_summary": {
                "has_rendered_vehicle_annotations": (
                    analysis.annotated_vehicle_frames > 0
                ),
                "unique_vehicle_tracks": analysis.unique_vehicle_tracks,
                "annotated_vehicle_frames": analysis.annotated_vehicle_frames,
                "stationary_annotations": analysis.stationary_annotations,
                "moving_annotations": analysis.moving_annotations,
                "official_vehicle_projections": (
                    analysis.official_vehicle_projections
                ),
                "ignored_distant_vehicle_projections": (
                    analysis.ignored_distant_vehicle_projections
                ),
                "ignored_overlapping_vehicle_projections": (
                    analysis.ignored_overlapping_vehicle_projections
                ),
                "ignored_nonvehicle_projections": analysis.ignored_nonvehicle_projections,
                "ignored_nonvehicle_type_counts": (
                    analysis.ignored_nonvehicle_type_counts
                ),
                "speed_source_counts": analysis.speed_source_counts,
                "annotation_sha256": analysis.annotation_digest,
                "overlay_mask_sha256": render_audit["overlay_mask_sha256"],
                "overlay_pixels": render_audit["overlay_pixels"],
                "preencode_background_identity": render_audit[
                    "preencode_background_identity"
                ],
            },
        }
        status, destination = write_sample(
            TaskSample(
                sample_id=identifier,
                input_video=input_video,
                target_video=target_video,
                prompt=PROMPT,
                task=TASK,
                source=source_record(candidate),
                pipeline={
                    "name": TASK_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": commit,
                },
                optional=optional,
            ),
            output_root,
        )
    return {
        "sample_id": identifier,
        "status": status,
        "directory": str(destination),
        "frame_count": analysis.frame_count,
        "annotated_vehicle_frames": analysis.annotated_vehicle_frames,
        "ignored_distant_vehicle_projections": (
            analysis.ignored_distant_vehicle_projections
        ),
        "ignored_overlapping_vehicle_projections": (
            analysis.ignored_overlapping_vehicle_projections
        ),
        "speed_source_counts": analysis.speed_source_counts,
        "preencode_background_identity": render_audit[
            "preencode_background_identity"
        ],
    }


def generate(
    *,
    raw_root: Path,
    source_inventory: Path,
    output_root: Path,
    commit: str,
    num_samples: int | None = None,
    ordinals: Iterable[int] | None = None,
    verify_raw: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    if not COMMIT_RE.fullmatch(commit):
        raise ValueError("pipeline commit must be a full lowercase Git SHA")
    inventory_payload = json.loads(source_inventory.read_text(encoding="utf-8"))
    candidates = load_inventory(source_inventory, require_complete_scope=True)
    selected = _selected_candidates(candidates, num_samples, ordinals)
    if workers < 1 or workers > 8:
        raise ValueError("workers must be between 1 and 8")
    output_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    work = [
        (candidate, raw_root, output_root, commit, verify_raw)
        for candidate in selected
    ]
    if workers == 1:
        results = list(map(_generate_candidate, work))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_generate_candidate, work, chunksize=1))
    counts = {"written": 0, "skipped": 0}
    for result in results:
        counts[result["status"]] += 1
    return {
        "schema_version": "task252-generation-result/1",
        "pipeline_commit": commit,
        "source_inventory_sha256": inventory_digest(inventory_payload),
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        **counts,
        "results": results,
    }
