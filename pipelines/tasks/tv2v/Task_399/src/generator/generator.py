"""Atomic deterministic Task_399 sample generation."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from core.base import atomic_publish, compute_sample_fingerprint

from .audit import audit_sample
from .config import (
    FPS,
    HEIGHT,
    NUM_FRAMES,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_NAME,
    WIDTH,
    candidate_config,
)
from .render import encoder_identity, render_candidate_frames, write_video


def _metadata(config: Any, *, commit: str, encoder: str) -> dict[str, Any]:
    media = {
        "file": "input_video.mp4",
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "num_frames": NUM_FRAMES,
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": config.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": f"{TASK_NAME}_procedural",
            "split": "generated",
            "sample_id": config.candidate_id,
            "uri": f"generator://{TASK_ID}/{config.candidate_id}",
        },
        "media": {
            "input": media,
            "target": {**media, "file": "target_video.mp4"},
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": config.as_optional(encoder_identity=encoder),
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def generate_candidate(
    candidate_index: int,
    *,
    output_root: str | Path,
    commit: str,
    current_encoder_identity: str | None = None,
) -> dict[str, Any]:
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    config = candidate_config(candidate_index)
    destination = root / config.sample_id
    encoder = current_encoder_identity or encoder_identity()

    if destination.exists():
        audit = audit_sample(
            destination,
            expected_commit=commit,
            current_encoder_identity=encoder,
        )
        return {
            "candidate_index": candidate_index,
            "sample_id": config.sample_id,
            "status": "validated-skip",
            "elapsed_seconds": 0.0,
            "audit": audit,
        }

    started = time.perf_counter()
    staging_parent = Path(tempfile.mkdtemp(prefix=f".{config.sample_id}.", dir=root))
    staging = staging_parent / config.sample_id
    staging.mkdir()
    try:
        input_frames, target_frames = render_candidate_frames(config)
        write_video(staging / "input_video.mp4", input_frames)
        write_video(staging / "target_video.mp4", target_frames)
        (staging / "prompt.txt").write_text(PROMPT, encoding="utf-8")
        metadata = _metadata(config, commit=commit, encoder=encoder)
        (staging / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        audit = audit_sample(
            staging,
            expected_commit=commit,
            current_encoder_identity=encoder,
        )
        atomic_publish(staging, destination)
        staging_parent.rmdir()
    except Exception:
        shutil.rmtree(staging_parent, ignore_errors=True)
        raise
    return {
        "candidate_index": candidate_index,
        "sample_id": config.sample_id,
        "status": "generated",
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "audit": audit,
    }


def generate_candidates(
    candidate_indices: Iterable[int],
    *,
    output_root: str | Path,
    commit: str,
) -> dict[str, Any]:
    ordered = list(candidate_indices)
    if len(ordered) != len(set(ordered)):
        raise ValueError("candidate index list contains duplicates")
    encoder = encoder_identity()
    started = time.perf_counter()
    results = [
        generate_candidate(
            index,
            output_root=output_root,
            commit=commit,
            current_encoder_identity=encoder,
        )
        for index in ordered
    ]
    return {
        "schema": "task399-generation-report/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_version": PIPELINE_VERSION,
        "commit": commit,
        "encoder_identity": encoder,
        "candidate_indices": ordered,
        "sample_count": len(results),
        "generated_count": sum(item["status"] == "generated" for item in results),
        "validated_skip_count": sum(item["status"] == "validated-skip" for item in results),
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "results": results,
    }
