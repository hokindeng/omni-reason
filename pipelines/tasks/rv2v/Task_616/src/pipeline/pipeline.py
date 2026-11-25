"""Atomic, resumable Task 616 sample generation."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from core.base import validate_sample_directory

from .cardiac import analyze_masks
from .config import (
    CANONICAL_ROOT_ENTRIES,
    INPUT_SIZE,
    PROMPT,
    REFERENCE_HEIGHT,
    REFERENCE_PATH,
    REFERENCE_WIDTH,
    SEGMENTATION_BYTES,
    TARGET_HEIGHT,
    TARGET_WIDTH,
)
from .inference import SegmentationResult, segment_frames, sha256_file
from .media import assert_video, write_video
from .metadata import build_metadata
from .render import (
    build_input_frames,
    build_reference_frames,
    build_target_frames,
)
from .source import Candidate, canonical_json_sha256, read_video

Segmenter = Callable[..., SegmentationResult]


def _write_new_bytes(path: Path, payload: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError(f"short write: {path}")
            offset += written
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_source_report(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schema_version") != "task616-source-census/1":
        raise ValueError("source report schema is not task616-source-census/1")
    if report.get("status") != "PASS" or report.get("qualified_count") != 10_030:
        raise ValueError("source report is not the complete 10,030-unit PASS census")
    if len(report.get("videos", {})) != 10_030:
        raise ValueError("source report does not bind all source videos")
    claimed = report.get("census_sha256")
    unsigned = dict(report)
    unsigned.pop("census_sha256", None)
    if claimed != canonical_json_sha256(unsigned):
        raise ValueError("source report census_sha256 is invalid")
    return report


def _validate_existing(
    destination: Path,
    candidate: Candidate,
    *,
    commit: str,
    source_video_sha256: str,
    model_sha256: str,
    feasibility_census_sha256: str,
) -> tuple[Path, bool]:
    validate_sample_directory(destination, expected_commit=commit)
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    if metadata["sample_id"] != candidate.sample_id:
        raise ValueError("existing sample has a different canonical identity")
    optional = metadata["optional"]
    checks = {
        "source_video_sha256": source_video_sha256,
        "segmentation_model_sha256": model_sha256,
        "generation_feasibility_census_sha256": feasibility_census_sha256,
        "input_video_sha256": sha256_file(destination / "input_video.mp4"),
        "target_video_sha256": sha256_file(destination / "target_video.mp4"),
        "reference_video_sha256": sha256_file(destination / REFERENCE_PATH),
        "prompt_sha256": sha256_file(destination / "prompt.txt"),
    }
    for key, observed in checks.items():
        if optional.get(key) != observed:
            raise ValueError(f"existing sample differs at {key}: {destination}")
    if (destination / "prompt.txt").read_bytes() != (PROMPT + "\n").encode("utf-8"):
        raise ValueError("existing sample Prompt differs from the frozen rule")
    return destination, True


def generate_sample(
    candidate: Candidate,
    *,
    source_root: Path,
    source_report: dict,
    weights_path: Path,
    output_root: Path,
    commit: str,
    feasibility_census_sha256: str,
    device: str,
    batch_size: int = 32,
    segmenter: Segmenter = segment_frames,
) -> tuple[Path, bool]:
    record = source_report["videos"].get(candidate.file_name)
    if record is None:
        raise ValueError(f"candidate absent from source census: {candidate.file_name}")
    if not isinstance(record, dict):
        raise TypeError(f"source census record is not an object: {candidate.file_name}")
    source_path = candidate.source_path(source_root)
    filelist_sha = sha256_file(source_root / "FileList.csv")
    if filelist_sha != source_report["source"]["filelist_sha256"]:
        raise ValueError("FileList.csv digest differs from Gate A census")
    source_sha = sha256_file(source_path)
    if source_sha != record.get("sha256"):
        raise ValueError(f"source video digest differs from census: {candidate.file_name}")
    if weights_path.stat().st_size != SEGMENTATION_BYTES:
        raise ValueError("segmentation checkpoint byte size differs from release")
    model_sha = sha256_file(weights_path)
    if model_sha != source_report["segmentation_model"]["sha256"]:
        raise ValueError("segmentation checkpoint digest differs from Gate A report")

    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / candidate.sample_id
    if destination.exists():
        return _validate_existing(
            destination,
            candidate,
            commit=commit,
            source_video_sha256=source_sha,
            model_sha256=model_sha,
            feasibility_census_sha256=feasibility_census_sha256,
        )

    source_frames, source_fps = read_video(source_path)
    if (
        list(source_frames.shape) != record["decoded_shape"]
        or abs(source_fps - float(record["container_fps"])) > 0.01
    ):
        raise ValueError(f"decoded source differs from census: {candidate.file_name}")
    normalization = source_report["normalization"]
    result = segmenter(
        source_frames,
        weights_path=weights_path,
        mean=tuple(normalization["mean_rgb"]),
        std=tuple(normalization["std_rgb"]),
        device=device,
        batch_size=batch_size,
    )
    analysis = analyze_masks(result.masks, result.frame_confidence)
    input_frames = build_input_frames(source_frames)
    reference_frames = build_reference_frames(source_frames)
    target_frames = build_target_frames(
        source_frames, result.masks, analysis, candidate.ef
    )
    temporary_parent = Path(
        tempfile.mkdtemp(prefix=f".{candidate.sample_id}.", dir=output_root)
    )
    temporary = temporary_parent / candidate.sample_id
    temporary.mkdir()
    try:
        input_path = temporary / "input_video.mp4"
        target_path = temporary / "target_video.mp4"
        reference_path = temporary / REFERENCE_PATH
        prompt_path = temporary / "prompt.txt"
        write_video(input_path, input_frames, source_fps)
        write_video(target_path, target_frames, source_fps)
        reference_path.parent.mkdir(parents=True, exist_ok=False)
        write_video(reference_path, reference_frames, source_fps)
        _write_new_bytes(prompt_path, (PROMPT + "\n").encode("utf-8"))
        input_info = assert_video(
            input_path,
            width=INPUT_SIZE,
            height=INPUT_SIZE,
            fps=source_fps,
            num_frames=len(source_frames),
        )
        target_info = assert_video(
            target_path,
            width=TARGET_WIDTH,
            height=TARGET_HEIGHT,
            fps=source_fps,
            num_frames=len(source_frames),
        )
        reference_info = assert_video(
            reference_path,
            width=REFERENCE_WIDTH,
            height=REFERENCE_HEIGHT,
            fps=source_fps,
            num_frames=len(source_frames),
        )
        metadata = build_metadata(
            candidate,
            commit=commit,
            input_info=input_info,
            target_info=target_info,
            reference_info=reference_info,
            reference_path=reference_path,
            prompt_path=prompt_path,
            source_video_sha256=source_sha,
            source_fps=source_fps,
            analysis=analysis,
            model_sha256=result.model_sha256,
            feasibility_census_sha256=feasibility_census_sha256,
        )
        _write_new_bytes(
            temporary / "metadata.json",
            (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        if {path.name for path in temporary.iterdir()} != CANONICAL_ROOT_ENTRIES:
            raise ValueError("new sample does not have the canonical RV2V shape")
        validate_sample_directory(temporary, expected_commit=commit)
        temporary.rename(destination)
        temporary_parent.rmdir()
        return destination, False
    except BaseException:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise
