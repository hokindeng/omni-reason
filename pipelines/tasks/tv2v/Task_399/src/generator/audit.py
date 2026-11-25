"""Task-specific media, transition, annotation, and identity audit."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np

from core.base import validate_sample

from .config import FPS, HEIGHT, NUM_FRAMES, PROMPT, WIDTH, candidate_config
from .render import (
    active_annotation_event,
    annotation_support_mask,
    encoder_identity,
    render_candidate_frames,
    write_video,
)

CODEC_MEAN_ABSOLUTE_RGB_LIMIT = 6.5
CODEC_P99_ABSOLUTE_RGB_LIMIT = 80.0


def decode_video(path: str | Path) -> np.ndarray:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24", bits_per_pixel=24)
    frames: list[np.ndarray] = []
    try:
        metadata = next(reader)
        width, height = metadata["size"]
        fps = float(metadata["fps"])
        for payload in reader:
            frame = np.frombuffer(payload, dtype=np.uint8)
            frames.append(frame.reshape((height, width, 3)).copy())
    finally:
        reader.close()
    if (width, height) != (WIDTH, HEIGHT):
        raise ValueError(f"video dimensions mismatch: {(width, height)}")
    if abs(fps - FPS) > 1e-6:
        raise ValueError(f"video FPS mismatch: {fps}")
    if len(frames) != NUM_FRAMES:
        raise ValueError(f"video frame count mismatch: {len(frames)}")
    return np.stack(frames, axis=0)


def _difference_metrics(observed: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    difference = np.abs(observed.astype(np.int16) - expected.astype(np.int16))
    return {
        "mean_absolute_rgb": float(np.mean(difference)),
        "p99_absolute_rgb": float(np.percentile(difference, 99)),
        "maximum_absolute_rgb": float(np.max(difference)),
    }


def _require_codec_fidelity(name: str, metrics: dict[str, float]) -> None:
    if (
        metrics["mean_absolute_rgb"] > CODEC_MEAN_ABSOLUTE_RGB_LIMIT
        or metrics["p99_absolute_rgb"] > CODEC_P99_ABSOLUTE_RGB_LIMIT
    ):
        raise ValueError(f"{name} codec fidelity exceeds reviewed bounds: {metrics}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_sample(
    sample_dir: str | Path,
    *,
    expected_commit: str,
    current_encoder_identity: str | None = None,
) -> dict[str, Any]:
    path = Path(sample_dir)
    metadata = validate_sample(
        path,
        expected_commit=expected_commit,
        expected_prompt=PROMPT,
    )
    candidate_index = metadata["optional"].get("candidate_index")
    if not isinstance(candidate_index, int):
        raise ValueError("metadata.optional.candidate_index must be an integer")
    config = candidate_config(candidate_index)
    if metadata["sample_id"] != config.sample_id:
        raise ValueError("sample ID disagrees with deterministic candidate mapping")
    observed_encoder = metadata["optional"].get("encoder_identity")
    if current_encoder_identity is None:
        current_encoder_identity = encoder_identity()
    if observed_encoder != current_encoder_identity:
        raise ValueError("sample encoder identity differs from current pinned encoder")
    if metadata["optional"] != config.as_optional(encoder_identity=current_encoder_identity):
        raise ValueError("metadata optional facts disagree with deterministic candidate config")

    input_frames = decode_video(path / "input_video.mp4")
    target_frames = decode_video(path / "target_video.mp4")
    expected_input, expected_target = render_candidate_frames(config)
    with tempfile.TemporaryDirectory(prefix="task399-audit-") as temporary:
        temporary_root = Path(temporary)
        reference_input = temporary_root / "input_video.mp4"
        reference_target = temporary_root / "target_video.mp4"
        write_video(reference_input, expected_input)
        write_video(reference_target, expected_target)
        expected_hashes = {
            "input_video.mp4": _sha256(reference_input),
            "target_video.mp4": _sha256(reference_target),
        }
    observed_hashes = {
        "input_video.mp4": _sha256(path / "input_video.mp4"),
        "target_video.mp4": _sha256(path / "target_video.mp4"),
    }
    if observed_hashes != expected_hashes:
        raise ValueError("encoded video bytes disagree with deterministic reconstruction")
    input_metrics = _difference_metrics(input_frames, expected_input)
    target_metrics = _difference_metrics(target_frames, expected_target)
    _require_codec_fidelity("Input", input_metrics)
    _require_codec_fidelity("Target", target_metrics)

    outside_differences: list[np.ndarray] = []
    unannotated_differences: list[np.ndarray] = []
    annotation_frame_count = 0
    exact_unannotated_frame_count = 0
    for frame_index in range(NUM_FRAMES):
        mask = annotation_support_mask(config, frame_index)
        if active_annotation_event(config, frame_index) is None:
            difference = np.abs(
                input_frames[frame_index].astype(np.int16)
                - target_frames[frame_index].astype(np.int16)
            )
            unannotated_differences.append(difference)
            if not np.any(difference):
                exact_unannotated_frame_count += 1
        else:
            annotation_frame_count += 1
        outside = ~mask
        outside_differences.append(
            np.abs(
                input_frames[frame_index].astype(np.int16)
                - target_frames[frame_index].astype(np.int16)
            )[outside]
        )
    outside_all = np.concatenate(outside_differences)
    preservation_metrics = {
        "mean_absolute_rgb": float(np.mean(outside_all)),
        "p99_absolute_rgb": float(np.percentile(outside_all, 99)),
        "maximum_absolute_rgb": float(np.max(outside_all)),
    }
    if preservation_metrics["mean_absolute_rgb"] > 0.8:
        raise ValueError(
            f"pixels outside annotation support changed too much: {preservation_metrics}"
        )
    if annotation_frame_count <= 0:
        raise ValueError("Target contains no annotation display frames")
    unannotated_all = np.concatenate(unannotated_differences)
    unannotated_metrics = {
        "mean_absolute_rgb": float(np.mean(unannotated_all)),
        "p99_absolute_rgb": float(np.percentile(unannotated_all, 99)),
        "maximum_absolute_rgb": float(np.max(unannotated_all)),
    }
    if (
        unannotated_metrics["mean_absolute_rgb"] > 0.2
        or unannotated_metrics["p99_absolute_rgb"] > 4.0
    ):
        raise ValueError(f"unannotated decoded-frame drift is too large: {unannotated_metrics}")

    transition_types = [event.transition_type for event in config.transitions]
    if len(transition_types) != 3 or len(set(transition_types)) != 3:
        raise ValueError("candidate must contain three distinct transition types")
    for event in config.transitions:
        if event.duration_frames != event.end_frame - event.start_frame + 1:
            raise ValueError("transition duration disagrees with inclusive boundary")
        if not event.type_label or event.type_label.upper() != event.type_label:
            raise ValueError("transition requires a human-readable uppercase type label")

    return {
        "schema": "task399-sample-audit/1",
        "sample_id": config.sample_id,
        "candidate_index": candidate_index,
        "transition_types": transition_types,
        "annotation_frame_count": annotation_frame_count,
        "exact_unannotated_frame_count": exact_unannotated_frame_count,
        "unannotated_stream_drift": unannotated_metrics,
        "input_codec_fidelity": input_metrics,
        "target_codec_fidelity": target_metrics,
        "outside_annotation_preservation": preservation_metrics,
        "deterministic_reencode_sha256": observed_hashes,
        "metadata_1_2": True,
        "prompt_exact": True,
        "valid": True,
    }


def audit_output_root(
    output_root: str | Path,
    *,
    expected_commit: str,
) -> dict[str, Any]:
    root = Path(output_root)
    encoder = encoder_identity()
    sample_paths = sorted(path for path in root.iterdir() if path.is_dir())
    if not sample_paths:
        raise ValueError("output root contains no sample directories")
    samples = [
        audit_sample(path, expected_commit=expected_commit, current_encoder_identity=encoder)
        for path in sample_paths
    ]
    sample_ids = [sample["sample_id"] for sample in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("duplicate sample IDs detected")
    fingerprints = []
    for path in sample_paths:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        fingerprints.append(metadata["identity"]["sample_fingerprint"])
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate sample fingerprints detected")
    return {
        "schema": "task399-output-audit/1",
        "expected_commit": expected_commit,
        "sample_count": len(samples),
        "payload_object_count": len(samples) * 4,
        "sample_ids": sample_ids,
        "unique_fingerprint_count": len(set(fingerprints)),
        "transition_types": sorted(
            {
                transition_type
                for sample in samples
                for transition_type in sample["transition_types"]
            }
        ),
        "samples": samples,
        "valid": True,
    }
