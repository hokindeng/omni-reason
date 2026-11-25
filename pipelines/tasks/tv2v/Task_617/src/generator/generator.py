"""Deterministic rendering, packaging, resume, and validation for Task_617."""

from __future__ import annotations

import json
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import PIL

from core.base import (
    FOUR_FILES,
    compute_sample_fingerprint,
    resolve_commit,
    sha256_file,
    validate_sample_directory,
)

from . import config
from .media import assert_video_contract, compare_counterfactual_pair, require_executable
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
    candidate_name = config.candidate_id(candidate_index)
    candidate_configuration = config.candidate_configuration(
        candidate_index, profile_name
    )
    optional = OrderedDict(
        [
            ("candidate_index", candidate_index),
            ("candidate_id", candidate_name),
            ("start_time_seconds", candidate.start_time_seconds),
            ("start_time_hms", config.time_label(candidate.start_time_seconds)),
            ("target_time_seconds", candidate.target_time_seconds),
            ("target_time_hms", config.time_label(candidate.target_time_seconds)),
            ("shift_minutes", candidate.shift_minutes),
            ("direction", candidate.direction),
            ("clock_style", config.style_dict(candidate.style)),
            ("render_profile", config.render_profile(profile_name)),
            (
                "candidate_configuration_sha256",
                config.sha256_json(candidate_configuration),
            ),
            (
                "authoritative_relation",
                "target_time=(input_time+shift_minutes*60) modulo 43200; "
                "the whole-minute shift preserves second-hand phase",
            ),
            (
                "preserved_controls",
                [
                    "clock_face",
                    "colors",
                    "frame_timing",
                    "ticking_speed",
                    "second_hand_phase",
                ],
            ),
            (
                "renderer",
                OrderedDict(
                    [
                        ("name", "Pillow procedural 2D + FFmpeg libx264"),
                        ("pillow_version", config.PILLOW_VERSION),
                        ("randomness", "none"),
                    ]
                ),
            ),
            ("reproducibility", "D3 byte deterministic on the pinned runtime"),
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
                        ("sample_id", candidate_name),
                        ("uri", f"generator://{config.TASK_ID}/{candidate_name}"),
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
    candidate = config.candidate_mapping(candidate_index)
    expected_prompt = config.prompt(candidate) + "\n"
    metadata = validate_sample_directory(
        sample_root,
        sample_id=config.sample_id(candidate_index),
        expected_commit=commit,
        expected_prompt=expected_prompt,
    )
    profile = config.render_profile(profile_name)
    input_media = assert_video_contract(
        sample_root / "input_video.mp4",
        width=int(profile["width"]),
        height=int(profile["height"]),
        fps=int(profile["fps"]),
        frames=int(profile["frames"]),
        role="input",
        ffprobe=ffprobe,
    )
    target_media = assert_video_contract(
        sample_root / "target_video.mp4",
        width=int(profile["width"]),
        height=int(profile["height"]),
        fps=int(profile["fps"]),
        frames=int(profile["frames"]),
        role="target",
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
    pair = compare_counterfactual_pair(
        sample_root / "input_video.mp4",
        sample_root / "target_video.mp4",
        candidate_index=candidate_index,
        profile_name=profile_name,
        ffmpeg=ffmpeg,
    )
    return {
        "sample_id": sample_root.name,
        "candidate_index": candidate_index,
        "candidate_id": config.candidate_id(candidate_index),
        "start_time_hms": config.time_label(candidate.start_time_seconds),
        "target_time_hms": config.time_label(candidate.target_time_seconds),
        "shift_minutes": candidate.shift_minutes,
        "style": candidate.style.key,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": {
            name: {
                "bytes": (sample_root / name).stat().st_size,
                "sha256": sha256_file(sample_root / name),
            }
            for name in sorted(FOUR_FILES)
        },
        "counterfactual_pair": pair,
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
            config.prompt(candidate_index) + "\n", encoding="utf-8"
        )
        profile = config.render_profile(profile_name)
        input_media = assert_video_contract(
            sample_root / "input_video.mp4",
            width=int(profile["width"]),
            height=int(profile["height"]),
            fps=int(profile["fps"]),
            frames=int(profile["frames"]),
            role="input",
            ffprobe=ffprobe,
        )
        target_media = assert_video_contract(
            sample_root / "target_video.mp4",
            width=int(profile["width"]),
            height=int(profile["height"]),
            fps=int(profile["fps"]),
            frames=int(profile["frames"]),
            role="target",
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
        sample_root.rename(destination)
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
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("candidate indices must be non-empty and unique")
    for index in indices:
        config.validate_candidate_index(index)
    commit = resolve_commit(repository_root, allow_dirty=allow_dirty)
    executables = {
        "ffmpeg": require_executable(ffmpeg),
        "ffprobe": require_executable(ffprobe),
    }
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
            ffmpeg=executables["ffmpeg"],
            ffprobe=executables["ffprobe"],
        )
        actions.append({"candidate_index": index, "action": action})
        samples.append(audit)
    return {
        "schema": "task617-generation-result/2",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "commit": commit,
        "profile": profile_name,
        "formal": profile_name == "formal" and not allow_dirty,
        "candidate_indices": indices,
        "sample_count": len(samples),
        "actions": actions,
        "samples": samples,
        "status": "PASS",
    }
