"""Deterministic four-file generation and validation for Task 234."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

from core.base import compute_sample_fingerprint, validate_metadata

from .config import DEFAULT_CONFIG, PipelineConfig, build_prompt
from .models import Candidate
from .video import (
    VideoProbe,
    canonical_dimension,
    decoded_frame_md5,
    probe_video,
    render_segment,
)


CANONICAL_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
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


def _build_metadata(
    candidate: Candidate,
    *,
    commit: str,
    source_probe: VideoProbe,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    split_frame: int,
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
            "sample_id": candidate.video_id,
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
        "optional": {
            "action_description": candidate.action_description,
            "official_filled_label": candidate.official_filled_label,
            "official_template": candidate.official_template,
            "placeholders": list(candidate.placeholders),
            "temporal_split": {
                "source_num_frames": source_probe.num_frames,
                "input_frame_start": 0,
                "input_frame_end_exclusive": split_frame,
                "target_frame_start": split_frame,
                "target_frame_end_exclusive": source_probe.num_frames,
            },
            "canonical_packaging": {
                "source_width": source_probe.width,
                "source_height": source_probe.height,
                "output_width": canonical_dimension(source_probe.width),
                "output_height": canonical_dimension(source_probe.height),
                "right_padding_pixels": source_probe.width % 2,
                "bottom_padding_pixels": source_probe.height % 2,
            },
        },
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    return metadata


def _expected_optional(
    candidate: Candidate, source_probe: VideoProbe, split_frame: int
) -> dict[str, Any]:
    return {
        "action_description": candidate.action_description,
        "official_filled_label": candidate.official_filled_label,
        "official_template": candidate.official_template,
        "placeholders": list(candidate.placeholders),
        "temporal_split": {
            "source_num_frames": source_probe.num_frames,
            "input_frame_start": 0,
            "input_frame_end_exclusive": split_frame,
            "target_frame_start": split_frame,
            "target_frame_end_exclusive": source_probe.num_frames,
        },
        "canonical_packaging": {
            "source_width": source_probe.width,
            "source_height": source_probe.height,
            "output_width": canonical_dimension(source_probe.width),
            "output_height": canonical_dimension(source_probe.height),
            "right_padding_pixels": source_probe.width % 2,
            "bottom_padding_pixels": source_probe.height % 2,
        },
    }


def validate_sample_dir(
    sample_dir: str | Path,
    *,
    candidate: Candidate,
    expected_commit: str,
    verify_decoded_frames: bool = False,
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
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"sample file is missing or empty: {path}")

    prompt_bytes = (root / "prompt.txt").read_bytes()
    expected_prompt = build_prompt(candidate.official_filled_label).encode("utf-8")
    if prompt_bytes != expected_prompt or prompt_bytes.endswith(b"\n"):
        raise ValueError("prompt.txt bytes do not match the frozen no-newline Prompt")

    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=root.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    if metadata["sample_id"] != candidate.sample_id or root.name != candidate.sample_id:
        raise ValueError("sample ID does not match deterministic candidate index")
    if metadata["task"] != {
        "id": config.task_id,
        "name": config.task_name,
        "modality": "v2v",
    }:
        raise ValueError("metadata task identity mismatch")
    if metadata["source"] != {
        "dataset": config.source_dataset,
        "split": candidate.split,
        "sample_id": candidate.video_id,
        "uri": candidate.source_uri(config),
    }:
        raise ValueError("metadata source identity mismatch")
    if metadata["pipeline"]["name"] != config.task_name:
        raise ValueError("metadata pipeline name mismatch")
    if metadata["pipeline"]["version"] != config.pipeline_version:
        raise ValueError("metadata pipeline version mismatch")

    source_probe = probe_video(candidate.video_path)
    split_frame = config.split_frame(source_probe.num_frames)
    expected_optional = _expected_optional(candidate, source_probe, split_frame)
    if metadata["optional"] != expected_optional:
        raise ValueError("metadata optional label/temporal facts mismatch")

    input_path = root / "input_video.mp4"
    target_path = root / "target_video.mp4"
    input_probe = probe_video(input_path)
    target_probe = probe_video(target_path)
    expected_media = {
        "input": input_probe.media_dict("input_video.mp4"),
        "target": target_probe.media_dict("target_video.mp4"),
    }
    if metadata["media"] != expected_media:
        raise ValueError("metadata media does not match output probes")
    if (
        input_probe.width != canonical_dimension(source_probe.width)
        or target_probe.width != canonical_dimension(source_probe.width)
        or input_probe.height != canonical_dimension(source_probe.height)
        or target_probe.height != canonical_dimension(source_probe.height)
        or input_probe.fps_fraction != source_probe.fps_fraction
        or target_probe.fps_fraction != source_probe.fps_fraction
        or input_probe.num_frames != split_frame
        or target_probe.num_frames != source_probe.num_frames - split_frame
    ):
        raise ValueError("Input/Target do not satisfy the exact native 40/60 split")
    if sha256_file(input_path) == sha256_file(target_path):
        raise ValueError("Input and Target are unexpectedly byte-identical")

    decoded_match: bool | None = None
    if verify_decoded_frames:
        source_input = decoded_frame_md5(
            candidate.video_path, start_frame=0, end_frame=split_frame
        )
        source_target = decoded_frame_md5(
            candidate.video_path,
            start_frame=split_frame,
            end_frame=source_probe.num_frames,
        )
        output_input = decoded_frame_md5(
            input_path,
            crop_width=source_probe.width,
            crop_height=source_probe.height,
        )
        output_target = decoded_frame_md5(
            target_path,
            crop_width=source_probe.width,
            crop_height=source_probe.height,
        )
        decoded_match = (
            source_input == output_input and source_target == output_target
        )
        if not decoded_match:
            raise ValueError("decoded output frames differ from the selected native source frames")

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
        "source_num_frames": source_probe.num_frames,
        "split_frame": split_frame,
        "input_num_frames": input_probe.num_frames,
        "target_num_frames": target_probe.num_frames,
        "fps": source_probe.fps,
        "source_width": source_probe.width,
        "source_height": source_probe.height,
        "output_width": input_probe.width,
        "output_height": input_probe.height,
        "right_padding_pixels": source_probe.width % 2,
        "bottom_padding_pixels": source_probe.height % 2,
        "decoded_frame_match": decoded_match,
        "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
        "files": files,
        "valid": True,
    }


def generate_candidate(
    candidate: Candidate,
    *,
    output_root: str | Path,
    commit: str,
    verify_decoded_frames: bool = False,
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
            expected_commit=commit,
            verify_decoded_frames=verify_decoded_frames,
            config=config,
        )
        return {"state": "verified-existing", **result}
    if not candidate.video_path.is_file():
        raise FileNotFoundError(
            f"source video {candidate.video_id} is missing: {candidate.video_path}"
        )

    source_probe = probe_video(candidate.video_path)
    split_frame = config.split_frame(source_probe.num_frames)
    stage_parent = Path(
        tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=str(output))
    )
    stage = stage_parent / candidate.sample_id
    stage.mkdir()
    try:
        input_probe = render_segment(
            candidate.video_path,
            stage / "input_video.mp4",
            start_frame=0,
            end_frame=split_frame,
            source_probe=source_probe,
            config=config,
        )
        target_probe = render_segment(
            candidate.video_path,
            stage / "target_video.mp4",
            start_frame=split_frame,
            end_frame=source_probe.num_frames,
            source_probe=source_probe,
            config=config,
        )
        (stage / "prompt.txt").write_bytes(
            build_prompt(candidate.official_filled_label).encode("utf-8")
        )
        metadata = _build_metadata(
            candidate,
            commit=commit,
            source_probe=source_probe,
            input_probe=input_probe,
            target_probe=target_probe,
            split_frame=split_frame,
            config=config,
        )
        (stage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        result = validate_sample_dir(
            stage,
            candidate=candidate,
            expected_commit=commit,
            verify_decoded_frames=verify_decoded_frames,
            config=config,
        )
        if sample_dir.exists():
            raise FileExistsError(f"refusing to overwrite concurrently created {sample_dir}")
        os.rename(stage, sample_dir)
        return {"state": "generated", **result}
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent)
