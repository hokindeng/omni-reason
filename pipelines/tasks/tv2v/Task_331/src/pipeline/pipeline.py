"""Four-file Task_331 generation, resume validation, and no-overwrite."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.base import (
    compute_sample_fingerprint,
    resolve_clean_commit,
    validate_metadata,
)

from .config import (
    DATASET,
    GENERATION_AUDIT_SCHEMA,
    PIPELINE_VERSION,
    PROMPT,
    SEMANTIC_CONTRACT,
    SOURCE_BUCKET,
    SOURCE_SPLIT,
    TASK_ID,
    TASK_NAME,
)
from .inventory import load_candidates
from .media import validate_media_pair
from .models import Candidate
from .rendering import (
    CandidateExcluded,
    materialize_motion,
    render_pair,
    sha256_file,
)

EXPECTED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def _repository_commit(repository_root: Path, formal: bool) -> str:
    if formal:
        return resolve_clean_commit(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if len(commit) != 40:
        raise ValueError("repository HEAD is not a full commit")
    return commit


def _visibility_summary(report: dict[str, Any]) -> dict[str, Any]:
    value = report["semantic_visibility"]
    return {
        role: {
            key: role_value[key]
            for key in (
                "minimum_pixels",
                "median_pixels",
                "maximum_pixels",
                "visible_frame_count",
                "visible_frame_fraction",
            )
        }
        for role, role_value in value.items()
    }


def _optional(candidate: Candidate, render: dict[str, Any]) -> dict[str, Any]:
    neutral = render["neutral_report"]
    semantic = render["semantic_report"]
    return {
        "scene_objects": {
            "names": list(candidate.object_names),
            "asset_ids": list(candidate.object_asset_ids),
            "roles": {
                "tool": {"index": 0, "asset_id": candidate.tool_asset_id},
                "target": {"index": 1, "asset_id": candidate.target_asset_id},
            },
        },
        "semantic_highlighting": {
            "render_basis": "semantic_id_buffer",
            "input_role_colors": SEMANTIC_CONTRACT["input"],
            "target_role_colors": SEMANTIC_CONTRACT["target"],
            "annotation_overlay": False,
            "geometry_or_pose_modified": False,
        },
        "camera": {
            "policy": "full_clip_union_fixed_camera",
            "eye_xyz": neutral["camera_eye"],
            "lookat_xyz": neutral["camera_lookat"],
            "distance_m": neutral["camera_distance_m"],
            "extent_m": neutral["camera_extent_m"],
            "bounds_min_xyz": neutral["camera_bounds_min"],
            "bounds_max_xyz": neutral["camera_bounds_max"],
        },
        "trajectory_identity": {
            "robot_sha256": neutral["robot_trajectory_sha256"],
            "objects_sha256": neutral["object_trajectory_sha256"],
            "input_target_exact": True,
        },
        "semantic_visibility": {
            "thresholds": {
                "minimum_role_pixels": SEMANTIC_CONTRACT["minimum_role_pixels"],
                "minimum_visible_frame_fraction": SEMANTIC_CONTRACT[
                    "minimum_visible_frame_fraction"
                ],
            },
            "target": _visibility_summary(semantic),
        },
        "source_contact_tensor_required": False,
        "source_contact_tensor_structurally_eligible": candidate.source_contact_eligible,
    }


def _metadata(
    candidate: Candidate,
    commit: str,
    media: dict[str, dict[str, Any]],
    render: dict[str, Any],
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": candidate.logical_motion,
            "uri": candidate.source_uri,
        },
        "media": {
            role: {
                "file": f"{role}_video.mp4",
                "width": int(media[role]["width"]),
                "height": int(media[role]["height"]),
                "fps": float(media[role]["fps"]),
                "num_frames": int(media[role]["num_frames"]),
            }
            for role in ("input", "target")
        },
        "pipeline": {
            "name": TASK_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": _optional(candidate, render),
        "identity": {"sample_fingerprint": ""},
    }
    value["identity"]["sample_fingerprint"] = compute_sample_fingerprint(value)
    validate_metadata(
        value,
        sample_id=candidate.sample_id,
        expected_commit=commit,
        require_1_2=True,
    )
    return value


def _validate_digest(value: Any, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or not set(value) <= set("0123456789abcdef")
    ):
        raise ValueError(f"existing {label} is not a SHA-256 digest")


def _validate_optional(metadata: dict[str, Any], candidate: Candidate) -> None:
    optional = metadata["optional"]
    if optional.get("scene_objects") != {
        "names": list(candidate.object_names),
        "asset_ids": list(candidate.object_asset_ids),
        "roles": {
            "tool": {"index": 0, "asset_id": candidate.tool_asset_id},
            "target": {"index": 1, "asset_id": candidate.target_asset_id},
        },
    }:
        raise ValueError("existing scene object roles disagree with the candidate")
    if optional.get("semantic_highlighting") != {
        "render_basis": "semantic_id_buffer",
        "input_role_colors": SEMANTIC_CONTRACT["input"],
        "target_role_colors": SEMANTIC_CONTRACT["target"],
        "annotation_overlay": False,
        "geometry_or_pose_modified": False,
    }:
        raise ValueError("existing semantic highlighting contract is invalid")
    camera = optional.get("camera")
    if not isinstance(camera, dict) or camera.get("policy") != (
        "full_clip_union_fixed_camera"
    ):
        raise ValueError("existing camera policy is invalid")
    for key in ("eye_xyz", "lookat_xyz", "bounds_min_xyz", "bounds_max_xyz"):
        if not isinstance(camera.get(key), list) or len(camera[key]) != 3:
            raise ValueError(f"existing camera {key} is invalid")
    if float(camera.get("distance_m", 0.0)) <= 0.0:
        raise ValueError("existing camera distance is invalid")
    trajectory = optional.get("trajectory_identity")
    if (
        not isinstance(trajectory, dict)
        or trajectory.get("input_target_exact") is not True
    ):
        raise ValueError("existing trajectory identity is invalid")
    _validate_digest(trajectory.get("robot_sha256"), "robot trajectory")
    _validate_digest(trajectory.get("objects_sha256"), "object trajectory")
    visibility = optional.get("semantic_visibility")
    if not isinstance(visibility, dict) or visibility.get("thresholds") != {
        "minimum_role_pixels": SEMANTIC_CONTRACT["minimum_role_pixels"],
        "minimum_visible_frame_fraction": SEMANTIC_CONTRACT[
            "minimum_visible_frame_fraction"
        ],
    }:
        raise ValueError("existing visibility thresholds are invalid")
    target_visibility = visibility.get("target")
    if not isinstance(target_visibility, dict):
        raise ValueError("existing target visibility is invalid")
    for role in ("tool", "target"):
        role_visibility = target_visibility.get(role)
        if not isinstance(role_visibility, dict) or float(
            role_visibility.get("visible_frame_fraction", -1.0)
        ) < float(SEMANTIC_CONTRACT["minimum_visible_frame_fraction"]):
            raise ValueError(f"existing {role} visibility is below threshold")
    if (
        optional.get("source_contact_tensor_required") is not False
        or optional.get("source_contact_tensor_structurally_eligible")
        is not candidate.source_contact_eligible
    ):
        raise ValueError("existing source contact-tensor disposition is invalid")


def validate_packet(
    sample_dir: Path,
    *,
    candidate: Candidate,
    expected_commit: str,
) -> dict[str, Any]:
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory is missing: {sample_dir}")
    names = {path.name for path in sample_dir.iterdir()}
    if names != EXPECTED_FILES:
        raise ValueError(f"sample has wrong file set: {sorted(names)}")
    for name in EXPECTED_FILES:
        if (sample_dir / name).stat().st_size <= 0:
            raise ValueError(f"sample file is empty: {name}")
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT:
        raise ValueError("existing Prompt does not match the frozen task Prompt")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["source"] != {
        "dataset": DATASET,
        "split": SOURCE_SPLIT,
        "sample_id": candidate.logical_motion,
        "uri": candidate.source_uri,
    }:
        raise ValueError("existing source identity disagrees with the candidate")
    _validate_optional(metadata, candidate)
    media = validate_media_pair(
        sample_dir / "input_video.mp4",
        sample_dir / "target_video.mp4",
        candidate,
    )
    for role in ("input", "target"):
        if metadata["media"][role] != {
            "file": f"{role}_video.mp4",
            **media[role],
        }:
            raise ValueError(f"existing {role} media disagrees with Metadata")
    return {
        "sample_id": candidate.sample_id,
        "status": "verified-existing",
        "input_sha256": sha256_file(sample_dir / "input_video.mp4"),
        "target_sha256": sha256_file(sample_dir / "target_video.mp4"),
    }


def _generate_one(
    *,
    s3: Any,
    candidate: Candidate,
    commit: str,
    renderer_command: Sequence[str],
    renderer_script: Path,
    motion_cache: Path,
    output_root: Path,
) -> dict[str, Any]:
    final_dir = output_root / candidate.sample_id
    if final_dir.exists():
        return validate_packet(
            final_dir,
            candidate=candidate,
            expected_commit=commit,
        )
    motion_path = materialize_motion(s3, candidate, motion_cache)
    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=str(output_root))
    )
    try:
        render = render_pair(
            candidate,
            renderer_command=renderer_command,
            renderer_script=renderer_script,
            motion_path=motion_path,
            work_dir=temp_dir,
        )
        shutil.copyfile(
            render["neutral_dir"] / "neutral.mp4",
            temp_dir / "input_video.mp4",
        )
        shutil.copyfile(
            render["semantic_dir"] / "semantic.mp4",
            temp_dir / "target_video.mp4",
        )
        shutil.rmtree(render["neutral_dir"])
        shutil.rmtree(render["semantic_dir"])
        (temp_dir / "prompt.txt").write_text(PROMPT, encoding="utf-8")
        media = validate_media_pair(
            temp_dir / "input_video.mp4",
            temp_dir / "target_video.mp4",
            candidate,
        )
        metadata = _metadata(candidate, commit, media, render)
        (temp_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        validate_packet(
            temp_dir,
            candidate=candidate,
            expected_commit=commit,
        )
        os.replace(temp_dir, final_dir)
    except BaseException:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    visibility = _visibility_summary(render["semantic_report"])
    return {
        "sample_id": candidate.sample_id,
        "status": "generated",
        "input_sha256": sha256_file(final_dir / "input_video.mp4"),
        "target_sha256": sha256_file(final_dir / "target_video.mp4"),
        "camera_eye": render["neutral_report"]["camera_eye"],
        "camera_lookat": render["neutral_report"]["camera_lookat"],
        "semantic_visibility": visibility,
    }


def select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None,
    sample_indexes: list[int] | None,
) -> list[Candidate]:
    if num_samples is not None and sample_indexes:
        raise ValueError("use either num_samples or sample_indexes, not both")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("num_samples must be non-negative")
        return candidates[:num_samples]
    if sample_indexes:
        if len(sample_indexes) != len(set(sample_indexes)):
            raise ValueError("sample indexes must be unique")
        if min(sample_indexes) < 0 or max(sample_indexes) >= len(candidates):
            raise ValueError("sample index is out of range")
        return [candidates[index] for index in sample_indexes]
    return candidates


def generate(
    *,
    repository_root: Path,
    candidate_inventory: Path,
    renderer_command: Sequence[str],
    renderer_script: Path,
    motion_cache: Path,
    output_root: Path,
    formal: bool,
    num_samples: int | None = None,
    sample_indexes: list[int] | None = None,
    s3: Any | None = None,
) -> dict[str, Any]:
    inventory, candidates = load_candidates(
        candidate_inventory,
        require_sealed=formal,
    )
    selected = select_candidates(
        candidates,
        num_samples=num_samples,
        sample_indexes=sample_indexes,
    )
    commit = _repository_commit(repository_root, formal)
    missing_cached_motions = [
        candidate
        for candidate in selected
        if not (motion_cache / f"{candidate.raw_sha256}.parquet").is_file()
    ]
    if missing_cached_motions and s3 is None:
        try:
            import boto3
        except ImportError as error:
            raise ValueError("boto3 is required for exact Raw reads") from error
        s3 = boto3.client("s3", region_name="us-east-2")
    results: list[dict[str, Any]] = []
    for candidate in selected:
        try:
            result = _generate_one(
                s3=s3,
                candidate=candidate,
                commit=commit,
                renderer_command=renderer_command,
                renderer_script=renderer_script,
                motion_cache=motion_cache,
                output_root=output_root,
            )
        except CandidateExcluded as error:
            result = {
                "sample_id": candidate.sample_id,
                "status": "excluded",
                "reason": str(error),
            }
        results.append(result)
    return {
        "schema_version": GENERATION_AUDIT_SCHEMA,
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_commit": commit,
        "formal": formal,
        "source_bucket": SOURCE_BUCKET,
        "candidate_inventory": inventory,
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "generated_count": sum(item["status"] == "generated" for item in results),
        "verified_existing_count": sum(
            item["status"] == "verified-existing" for item in results
        ),
        "excluded_count": sum(item["status"] == "excluded" for item in results),
        "results": results,
        "status": "PASS",
    }
