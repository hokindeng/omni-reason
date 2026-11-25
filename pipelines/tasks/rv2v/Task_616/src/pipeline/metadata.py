"""RV2V Metadata 1.0 construction for Task 616."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .cardiac import CardiacAnalysis
from .config import (
    DATASET_NAME,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    REFERENCE_PATH,
    SEGMENTATION_RELEASE,
    TASK_ID,
    TASK_NAME,
)
from .media import MediaInfo, sha256_file
from .render import coarse_ef_label
from .source import Candidate


def _array_sha256(array) -> str:
    return hashlib.sha256(array.astype("<f8", copy=False).tobytes()).hexdigest()


def build_metadata(
    candidate: Candidate,
    *,
    commit: str,
    input_info: MediaInfo,
    target_info: MediaInfo,
    reference_info: MediaInfo,
    reference_path: Path,
    prompt_path: Path,
    source_video_sha256: str,
    source_fps: float,
    analysis: CardiacAnalysis,
    model_sha256: str,
    feasibility_census_sha256: str,
) -> dict[str, Any]:
    optional = {
        "paired_lvef_percent": candidate.ef,
        "paired_lvef_category": coarse_ef_label(candidate.ef),
        "reference_information_policy": (
            "generic panel field labels only; no phase, frame, function, event, "
            "contour, or curve values"
        ),
        "source_file_name": candidate.file_name,
        "source_declared_fps": candidate.declared_fps,
        "source_container_fps": source_fps,
        "source_num_frames": candidate.declared_frames,
        "source_video_sha256": source_video_sha256,
        "segmentation_model": SEGMENTATION_RELEASE,
        "segmentation_model_sha256": model_sha256,
        "generation_feasibility_census_sha256": feasibility_census_sha256,
        "segmentation_threshold": "logit>0; largest 8-connected component",
        "segmentation_median_confidence": analysis.median_confidence,
        "lv_area_ratio_min": analysis.area_ratio_min,
        "lv_area_ratio_max": analysis.area_ratio_max,
        "lv_temporal_area_range_ratio": analysis.temporal_area_range_ratio,
        "end_diastole_frames_zero_based": list(analysis.ed_frames),
        "end_systole_frames_zero_based": list(analysis.es_frames),
        "normalized_volume_proxy_sha256_float64le": _array_sha256(
            analysis.normalized_volume
        ),
        "phase_rule": "negative smoothed LV-area derivative is systole; otherwise diastole",
        "input_video_sha256": input_info.sha256,
        "target_video_sha256": target_info.sha256,
        "reference_video_sha256": reference_info.sha256,
        "prompt_sha256": sha256_file(prompt_path),
        "medical_use": "research visualization only; not for diagnosis or clinical use",
    }
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": DATASET_NAME,
            "split": candidate.split.lower(),
            "sample_id": Path(candidate.file_name).stem,
            "uri": (
                "generator://HReynaud/EchoNet-Synthetic-v1@40cee17/"
                f"dynamic.zip#member=Videos/{candidate.file_name}"
            ),
        },
        "media": {
            "input": {
                "file": "input_video.mp4",
                "width": input_info.width,
                "height": input_info.height,
                "fps": input_info.fps,
                "num_frames": input_info.num_frames,
            },
            "target": {
                "file": "target_video.mp4",
                "width": target_info.width,
                "height": target_info.height,
                "fps": target_info.fps,
                "num_frames": target_info.num_frames,
            },
        },
        "reference": {
            "directory": "reference",
            "assets": [
                {
                    "path": REFERENCE_PATH,
                    "mime_type": "video/mp4",
                    "bytes": reference_path.stat().st_size,
                    "sha256": sha256_file(reference_path),
                    "properties": {
                        "width": reference_info.width,
                        "height": reference_info.height,
                        "fps": reference_info.fps,
                        "num_frames": reference_info.num_frames,
                    },
                }
            ],
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata, sample_id=candidate.sample_id, expected_commit=commit
    )
    return metadata
