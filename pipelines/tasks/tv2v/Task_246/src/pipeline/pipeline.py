"""Task 246 sample generation orchestration."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from core.base import TaskSample, probe_video, sample_fingerprint, validate_sample, write_sample

from .audit import audit_pair
from .config import PIPELINE_NAME, PIPELINE_VERSION, PROMPT, SOURCE_DATASET, TASK_ID, TASK_NAME
from .render import render_pair
from .source import Candidate


def select_candidates(
    candidates: list[Candidate], *, num_samples: int | None, sample_indices: list[int]
) -> list[Candidate]:
    if sample_indices:
        if len(sample_indices) != len(set(sample_indices)):
            raise ValueError("duplicate --sample-index")
        if any(index >= len(candidates) for index in sample_indices):
            raise ValueError("--sample-index outside candidate range")
        return [candidates[index] for index in sample_indices]
    if num_samples is not None:
        return candidates[:num_samples]
    return candidates


def _metadata(candidate: Candidate, commit: str, input_path: Path, target_path: Path) -> dict[str, Any]:
    input_media = probe_video(input_path)
    target_media = probe_video(target_path)
    optional = {
        "shape_id": candidate.shape_id,
        "photo_id": candidate.photo_id,
        "substance_id": candidate.substance_id,
        "substance": candidate.substance,
        "material_name_id": candidate.material_name_id,
        "material_name": candidate.material_name,
        "bsdf_id": candidate.bsdf_id,
        "reflectance": candidate.reflectance,
        "license_id": candidate.license_id,
        "license_name": candidate.license_name,
        "geometry_sha256": candidate.geometry_sha256,
        "input_temporal_mode": "smooth-camera-zoom-and-pan-with-region-outline",
        "target_temporal_mode": "progressive-overlay-opacity-and-outline",
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": "release-0",
            "sample_id": f"shape-{candidate.shape_id}",
            "uri": candidate.source_uri,
        },
        "media": {
            "input": {"file": "input_video.mp4", **input_media},
            "target": {"file": "target_video.mp4", **target_media},
        },
        "pipeline": {"name": PIPELINE_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = sample_fingerprint(metadata)
    return metadata


def generate_candidate(candidate: Candidate, output_root: Path, commit: str) -> dict[str, Any]:
    destination = output_root / candidate.sample_id
    if destination.exists():
        measured = validate_sample(
            destination,
            expected_sample_id=candidate.sample_id,
            expected_commit=commit,
        )
        relationship = audit_pair(
            candidate,
            destination / "input_video.mp4",
            destination / "target_video.mp4",
        )
        metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        return {
            "sample_id": candidate.sample_id,
            "state": "verified-existing",
            "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
            "media": measured,
            "relationship": relationship,
        }
    with tempfile.TemporaryDirectory(prefix="task246-render-") as temporary:
        stage = Path(temporary)
        input_path = stage / "input_video.mp4"
        target_path = stage / "target_video.mp4"
        render = render_pair(candidate, input_path, target_path)
        metadata = _metadata(candidate, commit, input_path, target_path)
        relationship = audit_pair(candidate, input_path, target_path)
        state = write_sample(
            output_root,
            candidate.sample_id,
            TaskSample(PROMPT, input_path, target_path, metadata),
            expected_commit=commit,
        )
    return {
        "sample_id": candidate.sample_id,
        "state": state,
        "shape_id": candidate.shape_id,
        "substance": candidate.substance,
        "material_name": candidate.material_name,
        "reflectance_present": candidate.reflectance is not None,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "render": render,
        "relationship": relationship,
    }
