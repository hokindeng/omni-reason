"""Deterministic four-file generation and validation for Task 282."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import Candidate
from .source import SourceObject
from .video import (
    VideoProbe,
    VideoResolver,
    audit_overlay_relationship,
    build_overlay_events,
    encode_clip,
    encode_overlay_target,
    probe_video,
)

CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def input_frame_count(candidate: Candidate, config: PipelineConfig) -> int:
    observed = candidate.normalized_input_frame_count(config)
    if observed != config.input_frames:
        raise ValueError("Task 282 Input window must normalize to exactly 81 frames")
    return config.input_frames


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def select_candidates(
    candidates: list[Candidate],
    *,
    num_samples: int | None,
    selected_indexes: Iterable[int],
) -> list[Candidate]:
    indexes = sorted(set(selected_indexes))
    if num_samples is not None and indexes:
        raise ValueError("--num-samples and --sample-index are mutually exclusive")
    if num_samples is not None:
        if num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        return candidates[:num_samples]
    if not indexes:
        return list(candidates)
    if indexes[0] < 0 or indexes[-1] >= len(candidates):
        raise ValueError("--sample-index is outside the candidate inventory")
    return [candidates[index] for index in indexes]


def _expected_optional(
    candidate: Candidate,
    *,
    source_object: SourceObject,
    source_probe: VideoProbe,
    config: PipelineConfig,
) -> dict[str, Any]:
    source_frames = input_frame_count(candidate, config)
    events = build_overlay_events(
        candidate.action_clips,
        input_frames=source_frames,
        window_start_seconds=candidate.window_start_seconds,
        config=config,
    )
    clip = candidate.action_clip
    event = events[0]
    action_clip = {
        **clip.inventory_record(),
        "timestamp_frame_audit": {
            "authority": "timestamps",
            "manifest_fps_based_start_delta_seconds": (
                clip.start_seconds - clip.start_frame / candidate.manifest_fps
            ),
            "manifest_fps_based_stop_delta_seconds": (
                clip.stop_seconds - clip.stop_frame / candidate.manifest_fps
            ),
        },
        "target_event": event.metadata_dict(config=config),
    }
    return {
        "participant_id": candidate.participant_id,
        "video_id": candidate.video_id,
        "source_object": source_object.metadata_dict(),
        "source_media_probe": {
            "duration_seconds": source_probe.duration_seconds,
            "fps": source_probe.fps,
            "num_frames": source_probe.num_frames,
            "width": source_probe.width,
            "height": source_probe.height,
            "codec_name": source_probe.codec_name,
            "pixel_format": source_probe.pixel_format,
            "color_range": source_probe.color_range,
            "video_streams": source_probe.video_streams,
            "audio_streams": source_probe.audio_streams,
            "data_streams": source_probe.data_streams,
        },
        "annotations": {
            "annotation_file": candidate.annotation_file,
            "annotation_sha256": candidate.annotation_sha256,
            "action_clip_count": 1,
            "action_clip": action_clip,
        },
        "temporal_relationship": {
            "input_unit": (
                "one fixed 81-frame source window containing the complete action "
                "clip when it is at most 40 normalized frames, otherwise only its "
                "first 40 normalized frames, with preceding real-video context"
            ),
            "clip_index_in_video": candidate.clip_index_in_video,
            "clip_source_seconds": [clip.start_seconds, clip.stop_seconds],
            "source_window_seconds": [
                candidate.window_start_seconds,
                candidate.window_stop_seconds,
            ],
            "source_window_policy": candidate.window_start_policy,
            "clip_retention_policy": candidate.clip_retention_policy,
            "retained_clip_source_seconds": [
                clip.start_seconds,
                candidate.retained_clip_stop_seconds,
            ],
            "padding_before_seconds": candidate.padding_before_seconds,
            "padding_after_seconds": candidate.padding_after_seconds,
            "input_frames": config.input_frames,
            "maximum_retained_clip_frames": config.maximum_retained_clip_frames,
            "normalized_action_clip_frames": (
                candidate.normalized_action_frame_count(config)
            ),
            "retained_action_clip_frames": candidate.retained_action_frames,
            "normalized_source_window_frames": source_frames,
            "input_frame_range": [0, source_frames - 1],
            "inserted_event_count": 1,
            "inserted_frames_per_event": config.freeze_frames,
            "inserted_seconds_per_event": config.freeze_seconds,
            "total_inserted_frames": config.freeze_frames,
            "target_frame_count": source_frames + config.freeze_frames,
            "all_input_frames_replayed_once_in_original_order": True,
        },
        "action_card": {
            "display_text_source": "official narration",
            "title": config.card_title,
            "placement": "bottom-right",
            "width_policy": "fit action text up to a 424 px maximum",
            "typography": {
                "title_font_size": config.card_title_font_size,
                "action_font_size": config.card_action_font_size,
                "action_line_height": config.card_action_line_height,
                "action_font_size_policy": "fixed across every action label",
            },
            "animation": {
                "name": "fade-float-dwell-fade",
                "entrance_frames": config.card_entrance_frames,
                "dwell_frames": config.card_dwell_frames,
                "exit_frames": config.card_exit_frames,
                "float_up_pixels": config.card_float_pixels,
            },
            "event_specific_layouts_recorded_under": (
                "optional.annotations.action_clip.target_event.card"
            ),
        },
        "source_video_manifest": {
            "duration_seconds": candidate.manifest_duration_seconds,
            "fps": candidate.manifest_fps,
            "width": candidate.manifest_width,
            "height": candidate.manifest_height,
            "video_info_sha256": candidate.video_info_sha256,
        },
    }


def _build_metadata(
    candidate: Candidate,
    *,
    commit: str,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    source_object: SourceObject,
    source_probe: VideoProbe,
    config: PipelineConfig,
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
            "split": candidate.split,
            "sample_id": candidate.action_clip.narration_id,
            "uri": candidate.source_uri(config),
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
            source_object=source_object,
            source_probe=source_probe,
            config=config,
        ),
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _validate_source(
    candidate: Candidate,
    resolver: VideoResolver,
    *,
    config: PipelineConfig,
) -> tuple[Path, VideoProbe, SourceObject]:
    source = resolver.resolve(candidate.video_id)
    source_object = resolver.record(candidate.video_id)
    if source_object.s3_uri != candidate.source_uri(config):
        raise ValueError(
            "source inventory URI disagrees with deterministic candidate URI"
        )
    probe = probe_video(source)
    if abs(probe.duration_seconds - candidate.manifest_duration_seconds) > 0.10:
        raise ValueError(
            "decoded source duration disagrees with official video manifest"
        )
    if (
        probe.width != candidate.manifest_width
        or probe.height != candidate.manifest_height
    ):
        raise ValueError(
            "decoded source geometry disagrees with official video manifest"
        )
    clip = candidate.action_clip
    if clip.start_seconds < 0 or candidate.window_start_seconds < 0:
        raise ValueError("candidate action/window starts before the source video")
    if candidate.window_stop_seconds > probe.duration_seconds + 0.10:
        raise ValueError("decoded source does not contain the action source window")
    return source, probe, source_object


def _validate_output_probe(
    probe: VideoProbe,
    *,
    role: str,
    config: PipelineConfig,
) -> None:
    if (
        probe.video_streams != 1
        or probe.audio_streams != 0
        or probe.data_streams != 0
        or probe.codec_name != "h264"
        or probe.pixel_format != config.video_pixel_format
        or probe.color_range not in {"tv", "unknown"}
        or (probe.width, probe.height) != (config.output_size, config.output_size)
        or abs(probe.fps - config.output_fps) > 0.01
    ):
        raise ValueError(f"{role} output violates the frozen media contract")


def validate_sample_dir(
    sample_dir: str | Path,
    *,
    candidate: Candidate,
    resolver: VideoResolver,
    expected_commit: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    root = Path(sample_dir)
    if not root.is_dir():
        raise ValueError(f"sample directory does not exist: {root}")
    observed_names = {item.name for item in root.iterdir()}
    if observed_names != CANONICAL_FILES:
        raise ValueError(
            f"sample must contain exactly {sorted(CANONICAL_FILES)}; "
            f"observed {sorted(observed_names)}"
        )
    for name in CANONICAL_FILES:
        path = root / name
        if not path.is_file() or path.is_symlink() or path.stat().st_size <= 0:
            raise ValueError(f"sample file is missing, empty, or a symlink: {path}")

    if (root / "prompt.txt").read_bytes() != config.prompt.encode("utf-8"):
        raise ValueError("prompt.txt bytes differ from the frozen no-newline Prompt")

    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=root.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if root.name != candidate.sample_id:
        raise ValueError(
            "sample directory does not match deterministic candidate index"
        )
    if metadata["task"] != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }:
        raise ValueError("metadata task identity mismatch")
    if metadata["source"] != {
        "dataset": config.source_dataset,
        "split": candidate.split,
        "sample_id": candidate.action_clip.narration_id,
        "uri": candidate.source_uri(config),
    }:
        raise ValueError("metadata source identity mismatch")
    if metadata["pipeline"] != {
        "name": config.task_name,
        "version": config.pipeline_version,
        "commit": expected_commit,
    }:
        raise ValueError("metadata pipeline provenance mismatch")
    _, source_probe, source_object = _validate_source(
        candidate,
        resolver,
        config=config,
    )
    if metadata["optional"] != _expected_optional(
        candidate,
        source_object=source_object,
        source_probe=source_probe,
        config=config,
    ):
        raise ValueError("metadata optional action/window facts mismatch")

    input_path = root / "input_video.mp4"
    target_path = root / "target_video.mp4"
    input_probe = probe_video(input_path)
    target_probe = probe_video(target_path)
    _validate_output_probe(input_probe, role="Input", config=config)
    _validate_output_probe(target_probe, role="Target", config=config)
    if metadata["media"] != {
        "input": input_probe.media_dict("input_video.mp4"),
        "target": target_probe.media_dict("target_video.mp4"),
    }:
        raise ValueError("metadata media does not match output probes")
    expected_input_frames = input_frame_count(candidate, config)
    if input_probe.num_frames != expected_input_frames:
        raise ValueError("Input does not contain the exact normalized source window")
    expected_inserted_frames = config.freeze_frames
    if target_probe.num_frames != input_probe.num_frames + expected_inserted_frames:
        raise ValueError("Target does not contain one hold for every action clip")
    expected_input_duration = expected_input_frames / config.output_fps
    expected_target_duration = target_probe.num_frames / config.output_fps
    if abs(input_probe.duration_seconds - expected_input_duration) > 0.01:
        raise ValueError("Input duration disagrees with its decoded frame count")
    if abs(target_probe.duration_seconds - expected_target_duration) > 0.01:
        raise ValueError("Target duration disagrees with its decoded frame count")
    if sha256_file(input_path) == sha256_file(target_path):
        raise ValueError("Input and Target are unexpectedly byte-identical")
    relationship_audit = audit_overlay_relationship(
        input_path,
        target_path,
        action_clips=candidate.action_clips,
        window_start_seconds=candidate.window_start_seconds,
        config=config,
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
        "split": candidate.split,
        "video_id": candidate.video_id,
        "narration_id": candidate.action_clip.narration_id,
        "clip_index_in_video": candidate.clip_index_in_video,
        "source_window_start_seconds": candidate.window_start_seconds,
        "source_window_stop_seconds": candidate.window_stop_seconds,
        "source_window_policy": candidate.window_start_policy,
        "clip_retention_policy": candidate.clip_retention_policy,
        "retained_clip_stop_seconds": candidate.retained_clip_stop_seconds,
        "retained_action_clip_frames": candidate.retained_action_frames,
        "padding_before_seconds": candidate.padding_before_seconds,
        "padding_after_seconds": candidate.padding_after_seconds,
        "action_clip_num_frames": candidate.normalized_action_frame_count(config),
        "action_clip_count": candidate.action_clip_count,
        "input_num_frames": input_probe.num_frames,
        "target_num_frames": target_probe.num_frames,
        "input_duration_seconds": input_probe.duration_seconds,
        "target_duration_seconds": target_probe.duration_seconds,
        "inserted_freeze_frames": expected_inserted_frames,
        "inserted_freeze_seconds": (
            candidate.action_clip_count * config.freeze_seconds
        ),
        "relationship_audit": relationship_audit,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files,
        "valid": True,
    }


def generate_candidate(
    candidate: Candidate,
    *,
    resolver: VideoResolver,
    output_root: str | Path,
    commit: str,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    sample_dir = output / candidate.sample_id
    if sample_dir.exists():
        result = validate_sample_dir(
            sample_dir,
            candidate=candidate,
            resolver=resolver,
            expected_commit=commit,
            config=config,
        )
        return {"state": "verified-existing", **result}

    source, source_probe, source_object = _validate_source(
        candidate,
        resolver,
        config=config,
    )
    stage_parent = Path(
        tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=str(output))
    )
    stage = stage_parent / candidate.sample_id
    stage.mkdir()
    try:
        input_probe = encode_clip(
            source,
            stage / "input_video.mp4",
            start_seconds=candidate.window_start_seconds,
            stop_seconds=candidate.window_stop_seconds,
            exact_frame_count=input_frame_count(candidate, config),
            config=config,
        )
        target_probe, _ = encode_overlay_target(
            stage / "input_video.mp4",
            stage / "target_video.mp4",
            action_clips=candidate.action_clips,
            window_start_seconds=candidate.window_start_seconds,
            config=config,
        )
        (stage / "prompt.txt").write_bytes(config.prompt.encode("utf-8"))
        metadata = _build_metadata(
            candidate,
            commit=commit,
            input_probe=input_probe,
            target_probe=target_probe,
            source_object=source_object,
            source_probe=source_probe,
            config=config,
        )
        (stage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        result = validate_sample_dir(
            stage,
            candidate=candidate,
            resolver=resolver,
            expected_commit=commit,
            config=config,
        )
        if sample_dir.exists():
            raise FileExistsError(
                f"refusing to overwrite concurrently created {sample_dir}"
            )
        os.rename(stage, sample_dir)
        return {"state": "generated", **result}
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent)
