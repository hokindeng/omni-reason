"""Deterministic, create-only four-file generation for Task 345."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from core.base import compute_sample_fingerprint, validate_metadata

from .config import DEFAULT_CONFIG, PipelineConfig
from .media import SourceResolver, VideoProbe, encode_pair, probe_output, sha256_file
from .models import Candidate

CANONICAL_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def select_candidates(
    candidates: list[Candidate], *, num_samples: int | None,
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


def source_uri(candidate: Candidate, config: PipelineConfig = DEFAULT_CONFIG) -> str:
    return (
        f"s3://__OMNI_TV2V_BUCKET__/{candidate.source_s3_key}"
        f"?versionId={candidate.source_s3_version_id}"
    )


def expected_optional(candidate: Candidate) -> dict[str, Any]:
    return {
        "annotation": {
            "file": candidate.annotation_file,
            "sha256": candidate.annotation_sha256,
            "video_id": candidate.video_id,
            "index": candidate.annotation_index,
            "sentence": candidate.sentence,
            "duration_seconds": candidate.annotation_duration_seconds,
            "start_seconds": candidate.annotation_start_seconds,
            "stop_seconds": candidate.annotation_stop_seconds,
        },
        "temporal_quantization": {
            "source_fps_numerator": candidate.source.fps_numerator,
            "source_fps_denominator": candidate.source.fps_denominator,
            "output_fps": DEFAULT_CONFIG.output_fps,
            "output_start_rule": "floor(start_seconds * output_fps)",
            "output_stop_rule": (
                "min(ceil(stop_seconds * output_fps), decoded_input_frames), exclusive"
            ),
            "output_start_frame": candidate.start_frame,
            "output_stop_frame_exclusive": candidate.stop_frame_exclusive,
            "source_sampling_rule": (
                "source_index = floor(output_frame * source_fps / output_fps)"
            ),
            "sampled_source_start_frame": candidate.source_frame_for_output(
                candidate.start_frame
            ),
            "sampled_source_stop_frame_exclusive": (
                candidate.source_frame_for_output(candidate.stop_frame_exclusive - 1) + 1
            ),
            "target_num_frames": candidate.target_num_frames,
        },
        "source_media": candidate.source.to_dict(),
        "source_object": {
            "key": candidate.source_s3_key,
            "version_id": candidate.source_s3_version_id,
            "size_bytes": candidate.source.size_bytes,
            "sha256": candidate.source.sha256,
            "upstream_url": candidate.source_upstream_url,
            "upstream_revision": candidate.source_upstream_revision,
        },
        "media_policy": {
            "input_scope": "complete eligible source video",
            "target_scope": "outward-rounded 12 FPS interval sampled from genuine source frames",
            "codec": "h264", "pixel_format": "yuv420p", "audio_streams": 0,
            "geometry": "source-native even dimensions",
            "frame_order": "distinct captured source frames in chronological order",
            "temporal_resampling": "deterministic source-rate-to-12 FPS frame selection",
            "interpolation": "none",
            "frame_replication": "none",
        },
    }


def build_metadata(
    candidate: Candidate, *, commit: str,
    input_probe: VideoProbe, target_probe: VideoProbe,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": candidate.sample_id,
        "task": {"id": config.task_id, "name": config.task_name, "modality": "v2v"},
        "source": {
            "dataset": config.source_dataset, "split": candidate.split,
            "sample_id": candidate.source_sample_id, "uri": source_uri(candidate, config),
        },
        "media": {
            "input": input_probe.media_dict("input_video.mp4"),
            "target": target_probe.media_dict("target_video.mp4"),
        },
        "pipeline": {
            "name": config.task_name, "version": config.pipeline_version,
            "commit": commit,
        },
        "optional": expected_optional(candidate),
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _validate_probe(
    probe: VideoProbe, *, role: str, candidate: Candidate,
    config: PipelineConfig,
) -> None:
    expected_frames = (
        candidate.input_num_frames
        if role == "Input" else candidate.target_num_frames
    )
    if (
        probe.video_streams != 1 or probe.audio_streams != 0
        or probe.codec_name != "h264" or probe.pixel_format != config.video_pixel_format
        or (probe.width, probe.height) != (candidate.source.width, candidate.source.height)
        or (probe.fps_numerator, probe.fps_denominator) != (config.output_fps, 1)
        or probe.num_frames != expected_frames
    ):
        raise ValueError(f"{role} output violates the frozen media contract")


def validate_sample_dir(
    sample_dir: str | Path, *, candidate: Candidate, resolver: SourceResolver,
    expected_commit: str, config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    root = Path(sample_dir)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"sample directory is absent or a symlink: {root}")
    entries = list(root.iterdir())
    if {item.name for item in entries} != CANONICAL_FILES or any(
        not item.is_file() or item.is_symlink() or item.stat().st_size <= 0 for item in entries
    ):
        raise ValueError("sample must contain exactly four non-empty regular files")
    if root.name != candidate.sample_id:
        raise ValueError("sample directory differs from deterministic candidate ID")
    if (root / "prompt.txt").read_bytes() != candidate.prompt.encode("utf-8"):
        raise ValueError("Prompt bytes differ from normalized frozen caption prompt")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=root.name, expected_commit=expected_commit)
    input_probe = probe_output(root / "input_video.mp4")
    target_probe = probe_output(root / "target_video.mp4")
    _validate_probe(input_probe, role="Input", candidate=candidate, config=config)
    _validate_probe(target_probe, role="Target", candidate=candidate, config=config)
    expected = build_metadata(
        candidate, commit=expected_commit, input_probe=input_probe,
        target_probe=target_probe, config=config,
    )
    if metadata != expected:
        raise ValueError("metadata differs from deterministic sample facts")
    resolver.resolve(candidate.source)
    files = {
        name: {"bytes": (root / name).stat().st_size, "sha256": sha256_file(root / name)}
        for name in sorted(CANONICAL_FILES)
    }
    return {
        "sample_id": candidate.sample_id, "candidate_index": candidate.index,
        "split": candidate.split, "video_id": candidate.video_id,
        "annotation_index": candidate.annotation_index,
        "source_num_frames": candidate.source.num_frames,
        "input_num_frames": input_probe.num_frames,
        "target_num_frames": candidate.target_num_frames,
        "annotation_start_seconds": candidate.annotation_start_seconds,
        "annotation_stop_seconds": candidate.annotation_stop_seconds,
        "quantized_start_seconds": candidate.start_frame / config.output_fps,
        "quantized_stop_seconds": candidate.stop_frame_exclusive / config.output_fps,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files, "valid": True,
    }


def generate_candidate(
    candidate: Candidate, *, resolver: SourceResolver, output_root: str | Path,
    commit: str, config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    candidate.validate()
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    sample_dir = output / candidate.sample_id
    if sample_dir.exists():
        return {"state": "verified-existing", **validate_sample_dir(
            sample_dir, candidate=candidate, resolver=resolver,
            expected_commit=commit, config=config,
        )}
    source_path = resolver.resolve(candidate.source)
    stage_parent = Path(tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=str(output)))
    stage = stage_parent / candidate.sample_id
    stage.mkdir()
    try:
        input_probe, target_probe = encode_pair(
            source_path, stage / "input_video.mp4", stage / "target_video.mp4",
            source=candidate.source, start_frame=candidate.start_frame,
            stop_frame_exclusive=candidate.stop_frame_exclusive, config=config,
        )
        (stage / "prompt.txt").write_bytes(candidate.prompt.encode("utf-8"))
        metadata = build_metadata(
            candidate, commit=commit, input_probe=input_probe,
            target_probe=target_probe, config=config,
        )
        (stage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        result = validate_sample_dir(
            stage, candidate=candidate, resolver=resolver,
            expected_commit=commit, config=config,
        )
        if sample_dir.exists():
            raise FileExistsError(f"refusing to overwrite concurrent sample: {sample_dir}")
        os.rename(stage, sample_dir)
        return {"state": "generated", **result}
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent)
