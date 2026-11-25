"""Deterministic packaging, validation, and resume for Task_662."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Iterable

import PIL

from core.base import compute_sample_fingerprint

from .contract import (
    FOUR_FILES,
    resolve_commit,
    sha256_file,
    validate_sample_directory,
)

from . import config
from .media import assert_video_contract, compare_timing_pair, require_executable
from .physics import validate_candidate_physics
from .render import render_video


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_metadata(
    *,
    candidate_index: int,
    commit: str,
    profile_name: str,
    input_media: dict[str, Any],
    target_media: dict[str, Any],
) -> OrderedDict[str, Any]:
    candidate = config.candidate_mapping(candidate_index)
    identifier = config.candidate_id(candidate_index)
    optional = OrderedDict(
        [
            ("candidate_index", candidate_index),
            ("candidate_id", identifier),
            ("variant", candidate.variant),
            ("seed", candidate.seed),
            ("defect", candidate.defect),
            ("scenario", candidate.scenario),
            ("timing_shift_frames", candidate.timing_shift_frames),
            (
                "timing_shift_seconds",
                candidate.timing_shift_frames / float(config.FORMAL_FPS),
            ),
            ("contact_frame", candidate.contact_frame),
            ("input_response_frame", candidate.input_response_frame),
            ("target_response_frame", candidate.target_response_frame),
            ("response_duration_frames", candidate.response_duration_frames),
            ("approach_distance_px", candidate.approach_distance_px),
            ("response_distance_px", candidate.response_distance_px),
            ("object_scale", candidate.object_scale),
            ("palette", config.palette_dict(candidate.palette)),
            ("render_profile", config.render_profile(profile_name)),
            (
                "candidate_configuration_sha256",
                config.candidate_configuration_sha256(
                    candidate_index, profile_name
                ),
            ),
            (
                "authoritative_relation",
                "the driver trajectory is identical in Input and Target; the "
                "passive-object response curve is identical and begins at the "
                "first geometric contact frame only in Target",
            ),
            (
                "preserved_controls",
                [
                    "initial_state",
                    "objects",
                    "camera",
                    "duration",
                    "appearance",
                    "driver_trajectory",
                    "passive_object_response_curve",
                    "final_state",
                ],
            ),
            (
                "renderer",
                OrderedDict(
                    [
                        ("name", "Pillow procedural 2D + FFmpeg libx264"),
                        ("pillow_version", config.PILLOW_VERSION),
                        ("external_visual_assets", []),
                        ("randomness", "none"),
                    ]
                ),
            ),
            (
                "reproducibility",
                "D2 authoritative-frame deterministic; D3 encoded-byte repeat "
                "requires formal clean-runtime evidence",
            ),
        ]
    )
    metadata: OrderedDict[str, Any] = OrderedDict(
        [
            ("schema_version", "1.2"),
            ("sample_id", config.sample_id(candidate_index)),
            (
                "task",
                OrderedDict(
                    [
                        ("id", config.TASK_ID),
                        ("name", config.TASK_NAME),
                        ("modality", "v2v"),
                    ]
                ),
            ),
            (
                "source",
                OrderedDict(
                    [
                        ("dataset", config.SOURCE_DATASET),
                        ("split", config.SOURCE_SPLIT),
                        ("sample_id", identifier),
                        ("uri", f"generator://{config.TASK_ID}/{identifier}"),
                    ]
                ),
            ),
            (
                "media",
                OrderedDict(
                    [
                        ("input", OrderedDict(input_media)),
                        ("target", OrderedDict(target_media)),
                    ]
                ),
            ),
            (
                "pipeline",
                OrderedDict(
                    [
                        ("name", config.PIPELINE_NAME),
                        ("version", config.PIPELINE_VERSION),
                        ("commit", commit),
                    ]
                ),
            ),
            ("optional", optional),
            ("identity", OrderedDict([("sample_fingerprint", "")])),
        ]
    )
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def validate_sample(
    sample_root: Path,
    *,
    candidate_index: int,
    commit: str,
    profile_name: str,
    ffmpeg: str,
    ffprobe: str,
) -> dict[str, Any]:
    validate_candidate_physics(candidate_index, profile_name)
    metadata = validate_sample_directory(
        sample_root,
        sample_id=config.sample_id(candidate_index),
        expected_commit=commit,
        expected_prompt=config.PROMPT + "\n",
    )
    input_media = assert_video_contract(
        sample_root / "input_video.mp4",
        role="input",
        profile_name=profile_name,
        ffprobe=ffprobe,
    )
    target_media = assert_video_contract(
        sample_root / "target_video.mp4",
        role="target",
        profile_name=profile_name,
        ffprobe=ffprobe,
    )
    expected_metadata = build_metadata(
        candidate_index=candidate_index,
        commit=commit,
        profile_name=profile_name,
        input_media=input_media,
        target_media=target_media,
    )
    if metadata != expected_metadata:
        raise ValueError(f"sample metadata drifted: {sample_root}")
    pair = compare_timing_pair(
        sample_root / "input_video.mp4",
        sample_root / "target_video.mp4",
        candidate_index=candidate_index,
        profile_name=profile_name,
        ffmpeg=ffmpeg,
    )
    candidate = config.candidate_mapping(candidate_index)
    return {
        "sample_id": sample_root.name,
        "candidate_index": candidate_index,
        "candidate_id": config.candidate_id(candidate_index),
        "defect": candidate.defect,
        "scenario": candidate.scenario,
        "timing_shift_frames": candidate.timing_shift_frames,
        "palette": candidate.palette.key,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": {
            name: {
                "bytes": (sample_root / name).stat().st_size,
                "sha256": sha256_file(sample_root / name),
            }
            for name in sorted(FOUR_FILES)
        },
        "timing_pair": pair,
        "status": "PASS",
    }


def _generate_one(
    *,
    output_root: Path,
    candidate_index: int,
    commit: str,
    profile_name: str,
    ffmpeg: str,
    ffprobe: str,
) -> tuple[str, dict[str, Any]]:
    current_sample_id = config.sample_id(candidate_index)
    destination = output_root / current_sample_id
    if destination.exists():
        return (
            "verified-existing",
            validate_sample(
                destination,
                candidate_index=candidate_index,
                commit=commit,
                profile_name=profile_name,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
            ),
        )

    with tempfile.TemporaryDirectory(
        prefix=f".{current_sample_id}-", dir=output_root
    ) as temporary:
        sample_root = Path(temporary) / current_sample_id
        sample_root.mkdir()
        render_video(
            sample_root / "input_video.mp4",
            candidate_index=candidate_index,
            role="input",
            profile_name=profile_name,
            ffmpeg=ffmpeg,
        )
        render_video(
            sample_root / "target_video.mp4",
            candidate_index=candidate_index,
            role="target",
            profile_name=profile_name,
            ffmpeg=ffmpeg,
        )
        (sample_root / "prompt.txt").write_text(
            config.PROMPT + "\n", encoding="utf-8"
        )
        input_media = assert_video_contract(
            sample_root / "input_video.mp4",
            role="input",
            profile_name=profile_name,
            ffprobe=ffprobe,
        )
        target_media = assert_video_contract(
            sample_root / "target_video.mp4",
            role="target",
            profile_name=profile_name,
            ffprobe=ffprobe,
        )
        _write_json(
            sample_root / "metadata.json",
            build_metadata(
                candidate_index=candidate_index,
                commit=commit,
                profile_name=profile_name,
                input_media=input_media,
                target_media=target_media,
            ),
        )
        audit = validate_sample(
            sample_root,
            candidate_index=candidate_index,
            commit=commit,
            profile_name=profile_name,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
        )
        os.rename(sample_root, destination)
    return "generated", audit


def generate_dataset(
    output_root: str | Path,
    *,
    repository_root: str | Path,
    candidate_indices: Iterable[int],
    profile_name: str,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    allow_dirty: bool = False,
) -> dict[str, Any]:
    if allow_dirty and profile_name != "preview":
        raise ValueError("--allow-dirty is restricted to non-formal preview output")
    if PIL.__version__ != config.PILLOW_VERSION:
        raise ValueError(
            f"Pillow identity mismatch: observed {PIL.__version__}, "
            f"expected {config.PILLOW_VERSION}"
        )
    indices = list(candidate_indices)
    if not indices or indices != sorted(set(indices)):
        raise ValueError("candidate indices must be non-empty, unique, and ascending")
    for index in indices:
        config.validate_candidate_index(index)
    commit = resolve_commit(repository_root, allow_dirty=allow_dirty)
    executable_ffmpeg = require_executable(ffmpeg)
    executable_ffprobe = require_executable(ffprobe)
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    for index in indices:
        action, audit = _generate_one(
            output_root=output,
            candidate_index=index,
            commit=commit,
            profile_name=profile_name,
            ffmpeg=executable_ffmpeg,
            ffprobe=executable_ffprobe,
        )
        actions.append({"candidate_index": index, "action": action})
        samples.append(audit)
    return {
        "schema": "task662-generation-result/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "commit": commit,
        "profile": profile_name,
        "formal": profile_name == "formal" and not allow_dirty,
        "candidate_indices": indices,
        "sample_count": len(samples),
        "defect_counts": dict(sorted(Counter(item["defect"] for item in samples).items())),
        "scenario_counts": dict(sorted(Counter(item["scenario"] for item in samples).items())),
        "actions": actions,
        "samples": samples,
        "status": "PASS",
    }
