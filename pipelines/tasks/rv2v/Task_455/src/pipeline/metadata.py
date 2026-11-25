"""RV2V Metadata 1.0 construction for Task 455."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DATASET_NAME,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_MEMBER,
    RAW_S3_URI,
    RAW_VERSION_ID,
    REFERENCE_PATH,
    SOURCE_SPLIT,
    TASK_ID,
    TASK_NAME,
)
from .media import MediaInfo, sha256_file
from .source import Candidate


def build_metadata(
    candidate: Candidate,
    *,
    commit: str,
    input_info: MediaInfo,
    target_info: MediaInfo,
    reference_path: Path,
    reference_width: int,
    reference_height: int,
) -> dict[str, Any]:
    optional = {
        "episode_index": candidate.episode_index,
        "publisher_episode_id": candidate.episode_id,
        "episode_offset": candidate.episode_offset,
        "episode_length": candidate.episode_length,
        "input_history_frame_range": [candidate.input_start, candidate.boundary],
        "target_frame_range": [candidate.boundary, candidate.target_end],
        "goal_frame": candidate.goal_frame,
        "boundary_cube_position_xyz_metres": list(candidate.boundary_position),
        "goal_cube_position_xyz_metres": list(candidate.goal_position),
        "boundary_cube_yaw_radians": candidate.boundary_yaw,
        "goal_cube_yaw_radians": candidate.goal_yaw,
        "cube_translation_metres": candidate.translation_metres,
        "cube_yaw_change_radians": candidate.yaw_radians,
        "goal_stability_translation_metres": candidate.stable_translation_metres,
        "goal_stability_yaw_radians": candidate.stable_yaw_radians,
        "simulator_target_position_xyz_metres": list(
            candidate.simulator_target_position
        ),
        "simulator_target_yaw_radians": candidate.simulator_target_yaw,
        "goal_target_translation_error_metres": (
            candidate.goal_target_translation_error_metres
        ),
        "goal_target_yaw_error_radians": candidate.goal_target_yaw_error_radians,
        "goal_position_first_settled_frame": (
            candidate.goal_position_first_settled_frame
        ),
        "goal_position_settled_lead_frames": (
            candidate.goal_position_settled_lead_frames
        ),
        "motion_stratum": candidate.motion_stratum,
    }
    source_uri = (
        f"{RAW_S3_URI}?versionId={RAW_VERSION_ID}#member={RAW_MEMBER}"
        f"&episode={candidate.episode_index}"
    )
    metadata: dict[str, Any] = {
        "schema_version": "1.0",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"},
        "source": {
            "dataset": DATASET_NAME,
            "split": SOURCE_SPLIT,
            "sample_id": f"episode-id-{candidate.episode_id}",
            "uri": source_uri,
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
                    "mime_type": "image/png",
                    "bytes": reference_path.stat().st_size,
                    "sha256": sha256_file(reference_path),
                    "properties": {
                        "width": reference_width,
                        "height": reference_height,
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
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=commit,
    )
    return metadata
