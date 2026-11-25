"""Formal multi-task generation and validation for Task 279 version 0.7."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py

from core.base import compute_sample_fingerprint, validate_metadata

from .cadence import ORDERED_VIEWS, audit_native_source_cadence
from .multitask_design import (
    ANNOTATION_REVISION,
    ANNOTATION_SAMPLED_FPS,
    ANNOTATION_REPOSITORY,
    PIPELINE_VERSION,
    PROMPT_COLOR_POLICY,
    SOURCE_REPOSITORY,
    SOURCE_REVISION,
    GateBTaskSpec,
    annotation_record_for_spec,
    annotation_s3_relative_path,
    build_prompt,
    complete_segment_raw_window,
    source_s3_relative_path,
)
from .source import sha256_file
from .video import (
    compare_video_to_source,
    encode_mosaic,
    probe_video,
)


MULTITASK_ENCODING_CRF = 12


TASK_ID = "Task_279"
TASK_NAME = "multiview_state_conditioned_robot_operation_continuation"
SOURCE_DATASET = "RoboMIND2.0-Agilex-mobile"
SOURCE_SPLIT = "success_episodes"
CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


@dataclass(frozen=True)
class MultiTaskCandidate:
    index: int
    spec: GateBTaskSpec
    split_sampled: int
    segment_sampled_range: tuple[int, int]
    trajectory_length: int
    source_fps: float
    input_raw_indices: tuple[int, ...]
    target_raw_indices: tuple[int, ...]
    state_raw_index: int
    source_instruction: str
    source_task_summary: str
    source_step_description: str

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def episode_id(self) -> str:
        return self.spec.episode_id

    @property
    def stratum(self) -> str:
        return self.spec.category

    @property
    def input_raw_range(self) -> tuple[int, int]:
        return (self.input_raw_indices[0], self.input_raw_indices[-1] + 1)

    @property
    def target_raw_range(self) -> tuple[int, int]:
        return (self.target_raw_indices[0], self.target_raw_indices[-1] + 1)


def _annotation_mapping(record: dict[str, Any]) -> tuple[int, ...]:
    value = record.get("sampled_frame_mapping")
    if not isinstance(value, dict) or not value:
        raise ValueError("official annotation mapping is missing")
    keys = [str(index) for index in range(len(value))]
    if list(value) != keys or not all(isinstance(value[key], int) for key in keys):
        raise ValueError("official annotation mapping is not canonical")
    mapping = tuple(value[key] for key in keys)
    if tuple(sorted(mapping)) != mapping or len(set(mapping)) != len(mapping):
        raise ValueError("official annotation mapping is not strictly increasing")
    return mapping


def load_candidate(
    *,
    index: int,
    spec: GateBTaskSpec,
    annotation_path: Path,
) -> MultiTaskCandidate:
    if (
        not annotation_path.is_file()
        or annotation_path.is_symlink()
        or annotation_path.stat().st_size != spec.annotation_size_bytes
        or sha256_file(annotation_path) != spec.annotation_sha256
    ):
        raise ValueError("official task annotation identity differs from the design")
    records = json.loads(annotation_path.read_text(encoding="utf-8"))
    record = annotation_record_for_spec(records, spec)
    meta = record["meta"]
    mapping = _annotation_mapping(record)
    segment = record["segments"][spec.segment_ordinal]
    source_fps = float(meta["fps"])
    trajectory_length = int(meta["trajectory_length"])
    split_sampled = int(segment["start_frame"])
    segment_stop_sampled = int(segment["end_frame"]) + 1
    input_raw, target_raw, state_raw = complete_segment_raw_window(
        sampled_mapping=mapping,
        split_sampled=split_sampled,
        segment_stop_sampled=segment_stop_sampled,
        source_fps=source_fps,
        trajectory_length=trajectory_length,
    )
    segment_stop_raw = (
        mapping[segment_stop_sampled]
        if segment_stop_sampled < len(mapping)
        else trajectory_length
    )
    if target_raw[0] != mapping[split_sampled] or target_raw[-1] + 1 != segment_stop_raw:
        raise ValueError("Target does not cover the complete semantic segment")
    return MultiTaskCandidate(
        index=index,
        spec=spec,
        split_sampled=split_sampled,
        segment_sampled_range=(split_sampled, segment_stop_sampled),
        trajectory_length=trajectory_length,
        source_fps=source_fps,
        input_raw_indices=input_raw,
        target_raw_indices=target_raw,
        state_raw_index=state_raw,
        source_instruction=str(meta["instruction"]).strip(),
        source_task_summary=str(record["task_summary"]).strip(),
        source_step_description=str(segment["step_description"]).strip(),
    )


def _embedded_instruction(handle: h5py.File) -> str:
    raw = handle["metadata"].attrs.get("language_instruction")
    if isinstance(raw, bytes):
        value = raw.decode("utf-8")
    elif isinstance(raw, str):
        value = raw
    else:
        raise ValueError("embedded language instruction is not scalar UTF-8")
    if not value.strip() or value != value.strip():
        raise ValueError("embedded language instruction is empty or untrimmed")
    return value


def _state(handle: h5py.File, raw_index: int) -> tuple[float, ...]:
    left = handle["puppet/arm_left_position_align/data"][raw_index]
    right = handle["puppet/arm_right_position_align/data"][raw_index]
    values = tuple(float(value) for value in left) + tuple(float(value) for value in right)
    if len(values) != 12:
        raise ValueError("boundary state is not the required 12D vector")
    return values


def audit_local_sources(
    *,
    candidate: MultiTaskCandidate,
    source_hdf5: Path,
    annotation_path: Path,
    payload_identity_preverified: bool = False,
) -> dict[str, Any]:
    spec = candidate.spec
    if (
        not source_hdf5.is_file()
        or source_hdf5.is_symlink()
        or source_hdf5.stat().st_size != spec.source_size_bytes
        or (
            not payload_identity_preverified
            and sha256_file(source_hdf5) != spec.source_sha256
        )
    ):
        raise ValueError("source HDF5 identity differs from the frozen design")
    if (
        not annotation_path.is_file()
        or annotation_path.is_symlink()
        or annotation_path.stat().st_size != spec.annotation_size_bytes
        or (
            not payload_identity_preverified
            and sha256_file(annotation_path) != spec.annotation_sha256
        )
    ):
        raise ValueError("annotation identity differs from the frozen design")
    with h5py.File(source_hdf5, "r") as handle:
        embedded = _embedded_instruction(handle)
        if embedded != candidate.source_instruction:
            raise ValueError("embedded and official instructions disagree")
        required = [
            "camera_observations/timestamp",
            "puppet/arm_left_position_align/data",
            "puppet/arm_right_position_align/data",
            *[
                f"camera_observations/color_images/{view}"
                for view in ORDERED_VIEWS
            ],
        ]
        if any(path not in handle for path in required):
            raise ValueError("source HDF5 is missing a required Task 279 dataset")
        if any(len(handle[path]) != candidate.trajectory_length for path in required):
            raise ValueError("source dataset length differs from the annotation")
    return {
        "source_hdf5": {
            "bytes": spec.source_size_bytes,
            "sha256": spec.source_sha256,
        },
        "annotation": {
            "bytes": spec.annotation_size_bytes,
            "sha256": spec.annotation_sha256,
        },
        "instruction_sources_agree": True,
    }


def _source_window_id(candidate: MultiTaskCandidate) -> str:
    start, stop = candidate.input_raw_range
    target_start, target_stop = candidate.target_raw_range
    return (
        f"{candidate.episode_id}#raw={start}:{stop};"
        f"target={target_start}:{target_stop}"
    )


def build_metadata(
    *,
    candidate: MultiTaskCandidate,
    commit: str,
    input_probe: Any,
    target_probe: Any,
    state: tuple[float, ...],
    source_inventory: dict[str, Any],
    run_scope: str = "gate-b",
) -> dict[str, Any]:
    if run_scope not in {"gate-b", "full"}:
        raise ValueError("run_scope must be gate-b or full")
    spec = candidate.spec
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "source": {
            "dataset": SOURCE_DATASET,
            "split": SOURCE_SPLIT,
            "sample_id": _source_window_id(candidate),
            "uri": source_inventory["trajectory"]["s3_uri"],
        },
        "media": {
            "input": input_probe.media_dict("input_video.mp4"),
            "target": target_probe.media_dict("target_video.mp4"),
        },
        "pipeline": {"name": TASK_NAME, "version": PIPELINE_VERSION, "commit": commit},
        "optional": {
            "task_family": spec.task_family,
            "risk_stratum": spec.category,
            "source_provenance": {
                "provider": "ModelScope",
                "repository": SOURCE_REPOSITORY,
                "revision": SOURCE_REVISION,
                "relative_hdf5_path": spec.source_relative_path,
                "annotation_repository": ANNOTATION_REPOSITORY,
                "annotation_revision": ANNOTATION_REVISION,
                "raw_objects": [
                    source_inventory["trajectory"],
                    source_inventory["annotation"],
                ],
            },
            "instruction": {
                "source_instruction": candidate.source_instruction,
                "source_task_summary": candidate.source_task_summary,
                "source_step_description": candidate.source_step_description,
                "model_visible_action": spec.prompt_action,
                "color_policy": PROMPT_COLOR_POLICY,
            },
            "view_alignment": {
                "method": "shared-contiguous-source-frame-index",
                "ordered_views": list(ORDERED_VIEWS),
                "mosaic_layout": "front|left|right",
                "annotation_sampled_fps": ANNOTATION_SAMPLED_FPS,
                "annotation_boundary_sampled_index": candidate.split_sampled,
                "semantic_segment_sampled_range": list(candidate.segment_sampled_range),
                "source_fps": candidate.source_fps,
                "output_fps": candidate.source_fps,
                "input_source_raw_range": list(candidate.input_raw_range),
                "target_source_raw_range": list(candidate.target_raw_range),
                "target_covers_complete_semantic_segment": True,
                "source_raw_ranges_adjacent": True,
                "timeline_policy": "consecutive-raw-frames-at-source-fps",
                "hardware_sync_claimed": False,
            },
            "robot_state": {
                "logical_alias": "puppet/joint_position",
                "source_frame_index": candidate.state_raw_index,
                "joint_order": "left_arm_6_then_right_arm_6",
                "units": "source_native_unspecified",
                "storage": "metadata-only-not-natural-language-prompt",
                "values": [float(f"{value:.6f}") for value in state],
            },
            "privacy": {
                "disposition": (
                    "gate-b-representative-pending-human-review"
                    if run_scope == "gate-b"
                    else "full-generated-from-gate-b-approved-contract"
                ),
            },
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def validate_sample_dir(
    sample_dir: Path,
    *,
    candidate: MultiTaskCandidate,
    source_hdf5: Path,
    annotation_path: Path,
    expected_commit: str,
    source_inventory: dict[str, Any],
    run_scope: str = "gate-b",
    source_payload_identity_preverified: bool = False,
) -> dict[str, Any]:
    if not sample_dir.is_dir() or sample_dir.is_symlink():
        raise ValueError("sample directory is missing or is a symlink")
    if {path.name for path in sample_dir.iterdir()} != CANONICAL_FILES:
        raise ValueError("sample must contain exactly four canonical files")
    if any(
        not (sample_dir / name).is_file()
        or (sample_dir / name).is_symlink()
        or (sample_dir / name).stat().st_size <= 0
        for name in CANONICAL_FILES
    ):
        raise ValueError("sample contains an invalid canonical file")
    audit_local_sources(
        candidate=candidate,
        source_hdf5=source_hdf5,
        annotation_path=annotation_path,
        payload_identity_preverified=source_payload_identity_preverified,
    )
    with h5py.File(source_hdf5, "r") as handle:
        state = _state(handle, candidate.state_raw_index)
    expected_prompt = build_prompt(candidate.spec.prompt_action)
    if (sample_dir / "prompt.txt").read_bytes() != expected_prompt.encode("utf-8"):
        raise ValueError("Prompt bytes differ from the selected task action")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=candidate.sample_id,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    input_probe = probe_video(sample_dir / "input_video.mp4")
    target_probe = probe_video(sample_dir / "target_video.mp4")
    for probe, expected_frames in (
        (input_probe, len(candidate.input_raw_indices)),
        (target_probe, len(candidate.target_raw_indices)),
    ):
        if (
            probe.video_streams != 1
            or probe.audio_streams != 0
            or probe.codec_name != "h264"
            or probe.pixel_format != "yuv420p"
            or (probe.width, probe.height) != (1920, 480)
            or abs(probe.fps - candidate.source_fps) > 0.01
            or probe.num_frames != expected_frames
        ):
            raise ValueError("output video violates the multi-task media contract")
    expected_metadata = build_metadata(
        candidate=candidate,
        commit=expected_commit,
        input_probe=input_probe,
        target_probe=target_probe,
        state=state,
        source_inventory=source_inventory,
        run_scope=run_scope,
    )
    if metadata != expected_metadata:
        raise ValueError("metadata differs from the frozen multi-task contract")
    with h5py.File(source_hdf5, "r") as handle:
        input_cadence = audit_native_source_cadence(
            handle,
            candidate.input_raw_indices,
            source_fps=candidate.source_fps,
            window="input",
        )
        target_cadence = audit_native_source_cadence(
            handle,
            candidate.target_raw_indices,
            source_fps=candidate.source_fps,
            window="target",
        )
        input_match = compare_video_to_source(
            handle,
            list(candidate.input_raw_indices),
            sample_dir / "input_video.mp4",
            ordered_views=ORDERED_VIEWS,
        )
        target_match = compare_video_to_source(
            handle,
            list(candidate.target_raw_indices),
            sample_dir / "target_video.mp4",
            ordered_views=ORDERED_VIEWS,
        )
    files = {
        name: {
            "bytes": (sample_dir / name).stat().st_size,
            "sha256": sha256_file(sample_dir / name),
        }
        for name in sorted(CANONICAL_FILES)
    }
    return {
        "sample_id": candidate.sample_id,
        "episode_id": candidate.episode_id,
        "task_family": candidate.spec.task_family,
        "risk_stratum": candidate.stratum,
        "prompt": expected_prompt,
        "input_frames": input_probe.num_frames,
        "target_frames": target_probe.num_frames,
        "source_fps": candidate.source_fps,
        "state_raw_index": candidate.state_raw_index,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "source_frame_match": {"input": input_match, "target": target_match},
        "source_payload_cadence": {"input": input_cadence, "target": target_cadence},
        "files": files,
        "valid": True,
    }


def generate_candidate(
    *,
    candidate: MultiTaskCandidate,
    source_hdf5: Path,
    annotation_path: Path,
    output_root: Path,
    commit: str,
    source_inventory: dict[str, Any],
    run_scope: str = "gate-b",
    source_payload_identity_preverified: bool = False,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / candidate.sample_id
    if destination.exists():
        return {
            "state": "verified-existing",
            **validate_sample_dir(
                destination,
                candidate=candidate,
                source_hdf5=source_hdf5,
                annotation_path=annotation_path,
                expected_commit=commit,
                source_inventory=source_inventory,
                run_scope=run_scope,
                source_payload_identity_preverified=(
                    source_payload_identity_preverified
                ),
            ),
        }
    audit_local_sources(
        candidate=candidate,
        source_hdf5=source_hdf5,
        annotation_path=annotation_path,
        payload_identity_preverified=source_payload_identity_preverified,
    )
    stage_parent = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=output_root))
    stage = stage_parent / candidate.sample_id
    stage.mkdir()
    try:
        with h5py.File(source_hdf5, "r") as handle:
            state = _state(handle, candidate.state_raw_index)
            input_probe = encode_mosaic(
                handle,
                list(candidate.input_raw_indices),
                stage / "input_video.mp4",
                ordered_views=ORDERED_VIEWS,
                fps=candidate.source_fps,
                crf=MULTITASK_ENCODING_CRF,
            )
            target_probe = encode_mosaic(
                handle,
                list(candidate.target_raw_indices),
                stage / "target_video.mp4",
                ordered_views=ORDERED_VIEWS,
                fps=candidate.source_fps,
                crf=MULTITASK_ENCODING_CRF,
            )
        (stage / "prompt.txt").write_text(
            build_prompt(candidate.spec.prompt_action), encoding="utf-8"
        )
        metadata = build_metadata(
            candidate=candidate,
            commit=commit,
            input_probe=input_probe,
            target_probe=target_probe,
            state=state,
            source_inventory=source_inventory,
            run_scope=run_scope,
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
            run_scope=run_scope,
            source_payload_identity_preverified=source_payload_identity_preverified,
        )
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite {destination}")
        os.rename(stage, destination)
        return {"state": "generated", **result}
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent)


def expected_source_keys(spec: GateBTaskSpec, *, raw_key_prefix: str) -> dict[str, str]:
    return {
        "trajectory": raw_key_prefix + source_s3_relative_path(spec),
        "annotation": raw_key_prefix + annotation_s3_relative_path(spec),
    }
