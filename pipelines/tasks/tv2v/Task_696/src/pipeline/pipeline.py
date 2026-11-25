from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata

from .config import DATASET, HALF_WINDOW_FRAMES, PIPELINE_VERSION, TASK_ID, TASK_NAME, build_prompt
from .media import decode_yuv420p, probe_video, render_pair, sha256_file, validate_media
from .models import Candidate
from .source import load_candidates

CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def _metadata(candidate: Candidate, commit: str, input_probe, target_probe) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": candidate.split,
            "sample_id": f"{candidate.recording_id}:step-{candidate.step_ordinal}",
            "uri": candidate.source_uri,
        },
        "media": {
            "input": input_probe.metadata("input_video.mp4"),
            "target": target_probe.metadata("target_video.mp4"),
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "recording_id": candidate.recording_id,
            "step_ordinal": candidate.step_ordinal,
            "step_id": candidate.step_id,
            "instruction": candidate.instruction,
            "activity_id": candidate.activity_id,
            "activity_name": candidate.activity_name,
            "person_id": candidate.person_id,
            "environment_id": candidate.environment_id,
            "has_errors": candidate.has_errors,
            "error_categories": list(candidate.error_categories),
            "annotation_range_seconds": {
                "start": candidate.annotation_start_seconds,
                "end": candidate.annotation_end_seconds,
            },
            "input_source_frame_range": {
                "start_inclusive": candidate.window_start_frame,
                "end_exclusive": candidate.boundary_frame,
            },
            "target_source_frame_range": {
                "start_inclusive": candidate.boundary_frame,
                "end_exclusive": candidate.window_end_frame,
            },
            "source_video_version_id": candidate.source_version_id,
            "source_video_sha256": candidate.source_sha256,
        },
        "identity": {"sample_fingerprint": ""},
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    return value


def validate_sample_dir(root: Path, *, candidate: Candidate, expected_commit: str, verify_decoded_frames: bool = False) -> dict:
    if not root.is_dir() or {item.name for item in root.iterdir()} != CANONICAL_FILES:
        raise ValueError("sample must contain exactly the four canonical files")
    for name in CANONICAL_FILES:
        if not (root / name).is_file() or (root / name).stat().st_size <= 0:
            raise ValueError(f"missing or empty canonical file: {name}")
    expected_prompt = build_prompt(candidate.instruction).encode("utf-8")
    if (root / "prompt.txt").read_bytes() != expected_prompt or expected_prompt.endswith(b"\n"):
        raise ValueError("prompt bytes differ from the frozen rule")
    source_probe = probe_video(candidate.source_path)
    if (
        source_probe.num_frames != candidate.source_num_frames
        or source_probe.fps_numerator != candidate.fps_numerator
        or source_probe.fps_denominator != candidate.fps_denominator
        or candidate.window_end_frame - candidate.window_start_frame != HALF_WINDOW_FRAMES * 2
        or candidate.boundary_frame - candidate.window_start_frame != HALF_WINDOW_FRAMES
    ):
        raise ValueError("source media differs from frozen candidate facts")
    input_probe = validate_media(root / "input_video.mp4", expected_fps=candidate.fps)
    target_probe = validate_media(root / "target_video.mp4", expected_fps=candidate.fps)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=candidate.sample_id, expected_commit=expected_commit, require_1_2=True)
    if metadata != _metadata(candidate, expected_commit, input_probe, target_probe):
        raise ValueError("metadata does not match candidate and actual media")
    if sha256_file(root / "input_video.mp4") == sha256_file(root / "target_video.mp4"):
        raise ValueError("Input and Target are unexpectedly byte-identical")
    decoded_match = None
    if verify_decoded_frames:
        source = decode_yuv420p(
            candidate.source_path,
            start_frame=candidate.window_start_frame,
            fps=candidate.fps,
            frames=HALF_WINDOW_FRAMES * 2,
        )
        frame_bytes = source_probe.width * source_probe.height * 3 // 2
        split_bytes = HALF_WINDOW_FRAMES * frame_bytes
        decoded_match = (
            len(source) == split_bytes * 2
            and source[:split_bytes] == decode_yuv420p(root / "input_video.mp4")
            and source[split_bytes:] == decode_yuv420p(root / "target_video.mp4")
        )
        if not decoded_match:
            raise ValueError("decoded Input/Target frames differ from the exact source window")
    return {
        "sample_id": candidate.sample_id,
        "status": "PASS",
        "decoded_source_match": decoded_match,
        "files": {
            name: {"bytes": (root / name).stat().st_size, "sha256": sha256_file(root / name)}
            for name in sorted(CANONICAL_FILES)
        },
    }


def generate_one(candidate: Candidate, *, output_root: Path, commit: str, verify_decoded_frames: bool = False) -> dict:
    destination = output_root / candidate.sample_id
    if destination.exists():
        return {"state": "verified-existing", **validate_sample_dir(destination, candidate=candidate, expected_commit=commit, verify_decoded_frames=verify_decoded_frames)}
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=output_root))
    try:
        render_pair(
            candidate.source_path,
            window_start_frame=candidate.window_start_frame,
            fps=candidate.fps,
            input_path=temporary / "input_video.mp4",
            target_path=temporary / "target_video.mp4",
        )
        (temporary / "prompt.txt").write_text(build_prompt(candidate.instruction), encoding="utf-8")
        input_probe = validate_media(temporary / "input_video.mp4", expected_fps=candidate.fps)
        target_probe = validate_media(temporary / "target_video.mp4", expected_fps=candidate.fps)
        metadata = _metadata(candidate, commit, input_probe, target_probe)
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        result = validate_sample_dir(temporary, candidate=candidate, expected_commit=commit, verify_decoded_frames=verify_decoded_frames)
        os.replace(temporary, destination)
        return {"state": "generated", **result}
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def generate(*, repository: Path, inventory: Path, source_root: Path, output_root: Path, indexes: list[int] | None, num_samples: int | None, formal: bool, verify_decoded_frames: bool = False) -> dict:
    payload, candidates = load_candidates(inventory, source_root)
    if indexes and num_samples is not None:
        raise ValueError("--sample-index and --num-samples are mutually exclusive")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        selected = candidates[:num_samples]
    elif indexes:
        unique = sorted(set(indexes))
        if unique and (unique[0] < 0 or unique[-1] >= len(candidates)):
            raise ValueError("sample index is outside the candidate inventory")
        selected = [candidates[index] for index in unique]
    else:
        selected = candidates
    commit = resolve_clean_commit(repository) if formal else subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    results = [generate_one(candidate, output_root=output_root, commit=commit, verify_decoded_frames=verify_decoded_frames) for candidate in selected]
    return {
        "schema_version": "task696-generation-audit/1",
        "pipeline_commit": commit,
        "candidate_inventory_digest": payload["inventory_digest"],
        "selected_count": len(selected),
        "generated_count": sum(row["state"] == "generated" for row in results),
        "verified_existing_count": sum(row["state"] == "verified-existing" for row in results),
        "verify_decoded_frames": verify_decoded_frames,
        "results": results,
        "status": "PASS",
    }
