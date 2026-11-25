"""Deterministic generation, resume, and validation for Task 279."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import h5py

from core.base import compute_sample_fingerprint, validate_metadata

from .config import (
    DEFAULT_CONFIG,
    INSTRUCTION_NORMALIZATION,
    MODEL_VISIBLE_OPERATION,
    PROMPT_TEMPLATE,
    PRIVACY_BLACKLIST_RAW_HALF_OPEN,
    PRIVACY_BLACKLIST_SAMPLED_HALF_OPEN,
    PipelineConfig,
    UPSTREAM_INSTRUCTION,
)
from .models import Candidate
from .source import (
    SourceAudit,
    SourceInventory,
    audit_source,
    sha256_file,
    state_at_boundary,
)
from .video import (
    VideoProbe,
    audit_source_payload_changes,
    encode_mosaic,
    probe_video,
)


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def build_prompt(instruction: str) -> str:
    upstream = instruction.strip()
    if upstream != UPSTREAM_INSTRUCTION:
        raise ValueError("Prompt normalization requires the exact reviewed instruction")
    prompt = PROMPT_TEMPLATE.format(instruction=MODEL_VISIBLE_OPERATION)
    if "\n" in prompt or not prompt:
        raise ValueError("Prompt must be one non-empty line")
    return prompt


def _output_fps(candidate: Candidate, config: PipelineConfig) -> float:
    return float(getattr(candidate, "output_fps", config.output_fps))


def _source_raw_range(candidate: Candidate, role: str) -> tuple[int, int]:
    explicit = getattr(candidate, f"{role}_source_raw_range", None)
    if explicit is not None:
        return tuple(explicit)
    indices = tuple(getattr(candidate, f"{role}_raw_indices"))
    return (indices[0], indices[-1] + 1)


def _source_window_id(candidate: Candidate, config: PipelineConfig) -> str:
    return f"{config.episode_id}#sampled={candidate.input_start}:{candidate.target_end}"


def _source_uri(
    candidate: Candidate,
    config: PipelineConfig,
    source_inventory: SourceInventory | None,
) -> str:
    if source_inventory is not None:
        return source_inventory.trajectory.s3_uri
    return (
        "generator://task279-local-preflight/"
        f"{config.expected_sha256}#sampled={candidate.input_start}:{candidate.target_end}"
    )


def _state_record(
    values: tuple[float, ...],
    *,
    candidate: Candidate,
    config: PipelineConfig,
) -> dict[str, Any]:
    return {
        "logical_alias": "puppet/joint_position",
        "semantics_status": "working_assumption",
        "source_fields": [
            f"/{config.state_left_path}",
            f"/{config.state_right_path}",
        ],
        "source_frame_index": candidate.state_raw_index,
        "joint_order": "left_arm_6_then_right_arm_6",
        "units": "source_native_unspecified",
        "storage": "metadata-only-not-model-conditioning",
        "values": [float(f"{value:.6f}") for value in values],
    }


def _expected_optional(
    candidate: Candidate,
    *,
    state: tuple[float, ...],
    source_audit: SourceAudit,
    config: PipelineConfig,
    source_inventory: SourceInventory | None,
) -> dict[str, Any]:
    source_provenance: dict[str, Any] = {
        "provider": "ModelScope",
        "repository": config.source_repository,
        "revision": config.source_revision,
        "relative_hdf5_path": config.source_relative_path,
        "hdf5_size_bytes": source_audit.size_bytes,
        "hdf5_sha256": source_audit.sha256,
        "trajectory_length": source_audit.trajectory_length,
        "annotation_sha256": source_audit.annotation_sha256,
    }
    source_mode = "local-preflight"
    if source_inventory is not None:
        source_mode = "canonical-versioned-raw-s3"
        source_provenance["source_inventory_sha256"] = (
            source_inventory.source_inventory_sha256
        )
        source_provenance["raw_objects"] = [
            item.safe_record() for item in source_inventory.objects
        ]
    return {
        "assumption_contract_id": config.assumption_contract_id,
        "source_mode": source_mode,
        "source_provenance": source_provenance,
        "instruction": {
            "authority": "embedded_hdf5_language_instruction",
            "upstream_text": UPSTREAM_INSTRUCTION,
            "embedded_group": config.embedded_instruction_group,
            "embedded_attribute": config.embedded_instruction_attribute,
            "embedded_sha256": source_audit.embedded_instruction_sha256,
            "sidecar_field": config.sidecar_instruction_field,
            "sidecar_sha256": source_audit.sidecar_instruction_sha256,
            "agreement": "strict-equality-after-trim",
            "sources_agree": True,
            "model_visible_operation": MODEL_VISIBLE_OPERATION,
            "model_visible_normalization": INSTRUCTION_NORMALIZATION,
        },
        "view_alignment": {
            "semantics_status": "working_assumption",
            "method": "shared_episode_frame_index",
            "ordered_views": list(config.ordered_views),
            "mosaic_layout": "front|left|right",
            "annotation_sampled_fps": config.annotation_fps,
            "output_fps": _output_fps(candidate, config),
            "raw_timeline_selection": "uniform-30fps-from-contiguous-source-windows",
            "input_sampled_range": [candidate.input_start, candidate.split],
            "target_sampled_range": [candidate.split, candidate.target_end],
            "input_source_raw_range": list(_source_raw_range(candidate, "input")),
            "target_source_raw_range": list(_source_raw_range(candidate, "target")),
            "input_raw_indices": list(candidate.input_raw_indices),
            "target_raw_indices": list(candidate.target_raw_indices),
            "sampled_timeline_adjacent": True,
            "source_raw_ranges_adjacent": True,
            "hardware_sync_claimed": False,
        },
        "robot_state": _state_record(
            state,
            candidate=candidate,
            config=config,
        ),
        "privacy": {
            "excluded_sampled_ranges": [
                list(value) for value in config.privacy_excluded_sampled_ranges
            ],
            "excluded_raw_ranges": [
                list(value) for value in config.privacy_excluded_raw_ranges
            ],
            "candidate_intersects_exclusion": False,
            "disposition": config.privacy_disposition,
        },
        "risk_stratum": candidate.stratum,
        "source_timestamp_audit": {
            "count": source_audit.trajectory_length,
            "unique_count": source_audit.timestamp_unique_count,
            "duplicate_count": source_audit.timestamp_duplicate_count,
            "used_for_output_timeline": False,
        },
    }


def _build_metadata(
    candidate: Candidate,
    *,
    commit: str,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    state: tuple[float, ...],
    source_audit: SourceAudit,
    config: PipelineConfig,
    source_inventory: SourceInventory | None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {
            "id": config.task_id,
            "name": config.task_name,
            "modality": "v2v",
        },
        "source": {
            "dataset": config.source_dataset,
            "split": config.source_split,
            "sample_id": _source_window_id(candidate, config),
            "uri": _source_uri(candidate, config, source_inventory),
        },
        "media": {
            "input": input_probe.media_dict("input_video.mp4"),
            "target": target_probe.media_dict("target_video.mp4"),
        },
        "pipeline": {
            "name": config.task_name,
            "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": _expected_optional(
            candidate,
            state=state,
            source_audit=source_audit,
            config=config,
            source_inventory=source_inventory,
        ),
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _validate_probe(
    probe: VideoProbe,
    *,
    expected_frames: int,
    expected_fps: float,
    config: PipelineConfig,
) -> None:
    if (
        probe.video_streams != 1
        or probe.audio_streams != 0
        or probe.codec_name != "h264"
        or probe.pixel_format != "yuv420p"
        or (probe.width, probe.height) != (config.mosaic_width, config.mosaic_height)
        or abs(probe.fps - expected_fps) > 0.01
        or probe.num_frames != expected_frames
    ):
        raise ValueError("output video violates the frozen media contract")


def validate_sample_dir(
    sample_dir: str | Path,
    *,
    candidate: Candidate,
    source_hdf5: str | Path,
    annotation_path: str | Path,
    expected_commit: str,
    source_inventory: SourceInventory | None = None,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    root = Path(sample_dir)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("sample directory is missing or is a symlink")
    if {path.name for path in root.iterdir()} != CANONICAL_FILES:
        raise ValueError("sample must contain exactly four canonical files")
    for name in CANONICAL_FILES:
        path = root / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise ValueError(f"canonical file is missing, empty, or symlink: {name}")

    source_audit = audit_source(source_hdf5, annotation_path, config=config)
    with h5py.File(source_hdf5, "r") as handle:
        state = state_at_boundary(handle, candidate.state_raw_index, config=config)
    expected_prompt = build_prompt(source_audit.instruction)
    if (root / "prompt.txt").read_bytes() != expected_prompt.encode("utf-8"):
        raise ValueError("Prompt bytes differ from the natural-language contract")

    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["task"] != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }:
        raise ValueError("metadata task identity differs from frozen Task 279")
    if metadata["source"] != {
        "dataset": config.source_dataset,
        "split": config.source_split,
        "sample_id": _source_window_id(candidate, config),
        "uri": _source_uri(candidate, config, source_inventory),
    }:
        raise ValueError("metadata source identity differs from the selected source mode")
    if metadata["pipeline"] != {
        "name": config.task_name,
        "version": config.pipeline_version,
        "commit": expected_commit,
    }:
        raise ValueError("metadata pipeline identity differs from producing contract")
    expected_optional = _expected_optional(
        candidate,
        state=state,
        source_audit=source_audit,
        config=config,
        source_inventory=source_inventory,
    )
    if metadata["optional"] != expected_optional:
        raise ValueError("metadata optional facts differ from frozen source/window")

    input_probe = probe_video(root / "input_video.mp4")
    target_probe = probe_video(root / "target_video.mp4")
    _validate_probe(
        input_probe,
        expected_frames=len(candidate.input_raw_indices),
        expected_fps=_output_fps(candidate, config),
        config=config,
    )
    _validate_probe(
        target_probe,
        expected_frames=len(candidate.target_raw_indices),
        expected_fps=_output_fps(candidate, config),
        config=config,
    )
    if metadata["media"] != {
        "input": input_probe.media_dict("input_video.mp4"),
        "target": target_probe.media_dict("target_video.mp4"),
    }:
        raise ValueError("metadata media differs from full output probes")
    if sha256_file(root / "input_video.mp4") == sha256_file(root / "target_video.mp4"):
        raise ValueError("Input and Target are unexpectedly byte-identical")

    from .video import compare_video_to_source

    with h5py.File(source_hdf5, "r") as handle:
        input_source_cadence = audit_source_payload_changes(
            handle,
            list(candidate.input_raw_indices),
            ordered_views=config.ordered_views,
        )
        target_source_cadence = audit_source_payload_changes(
            handle,
            list(candidate.target_raw_indices),
            ordered_views=config.ordered_views,
        )
        input_source_match = compare_video_to_source(
            handle,
            list(candidate.input_raw_indices),
            root / "input_video.mp4",
            ordered_views=config.ordered_views,
        )
        target_source_match = compare_video_to_source(
            handle,
            list(candidate.target_raw_indices),
            root / "target_video.mp4",
            ordered_views=config.ordered_views,
        )

    files = {
        name: {
            "bytes": (root / name).stat().st_size,
            "sha256": sha256_file(root / name),
        }
        for name in sorted(CANONICAL_FILES)
    }
    return {
        "sample_id": candidate.sample_id,
        "candidate_index": candidate.index,
        "risk_stratum": candidate.stratum,
        "input_frames": input_probe.num_frames,
        "target_frames": target_probe.num_frames,
        "state_raw_index": candidate.state_raw_index,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "source_mode": (
            "canonical-versioned-raw-s3"
            if source_inventory is not None
            else "local-preflight"
        ),
        "source_frame_match": {
            "input": input_source_match,
            "target": target_source_match,
        },
        "source_payload_cadence": {
            "input": input_source_cadence,
            "target": target_source_cadence,
        },
        "files": files,
        "valid": True,
    }


def generate_candidate(
    candidate: Candidate,
    *,
    source_hdf5: str | Path,
    annotation_path: str | Path,
    output_root: str | Path,
    commit: str,
    source_inventory: SourceInventory | None = None,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    sample_dir = output / candidate.sample_id
    if sample_dir.exists():
        result = validate_sample_dir(
            sample_dir,
            candidate=candidate,
            source_hdf5=source_hdf5,
            annotation_path=annotation_path,
            expected_commit=commit,
            source_inventory=source_inventory,
            config=config,
        )
        return {"state": "verified-existing", **result}

    source_audit = audit_source(source_hdf5, annotation_path, config=config)
    stage_parent = Path(
        tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=str(output))
    )
    stage = stage_parent / candidate.sample_id
    stage.mkdir()
    try:
        with h5py.File(source_hdf5, "r") as handle:
            state = state_at_boundary(handle, candidate.state_raw_index, config=config)
            input_probe = encode_mosaic(
                handle,
                list(candidate.input_raw_indices),
                stage / "input_video.mp4",
                ordered_views=config.ordered_views,
                fps=_output_fps(candidate, config),
            )
            target_probe = encode_mosaic(
                handle,
                list(candidate.target_raw_indices),
                stage / "target_video.mp4",
                ordered_views=config.ordered_views,
                fps=_output_fps(candidate, config),
            )
        prompt = build_prompt(source_audit.instruction)
        (stage / "prompt.txt").write_bytes(prompt.encode("utf-8"))
        metadata = _build_metadata(
            candidate,
            commit=commit,
            input_probe=input_probe,
            target_probe=target_probe,
            state=state,
            source_audit=source_audit,
            config=config,
            source_inventory=source_inventory,
        )
        (stage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        result = validate_sample_dir(
            stage,
            candidate=candidate,
            source_hdf5=source_hdf5,
            annotation_path=annotation_path,
            expected_commit=commit,
            source_inventory=source_inventory,
            config=config,
        )
        if sample_dir.exists():
            raise FileExistsError(f"refusing to overwrite {sample_dir}")
        os.rename(stage, sample_dir)
        return {"state": "generated", **result}
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent)
