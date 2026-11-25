"""Deterministic HyperKvasir candidate discovery and four-file generation."""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

from core.base import TaskSample, write_sample

from . import config
from .sources import archive_member_for, expand_data_units, load_catalog, sha256_file
from .video import annotate, decode_selected, encode


def _raw_paths(raw_root: Path) -> tuple[Path, Path]:
    archive = raw_root / "source" / "hyper-kvasir-videos.zip"
    metadata = raw_root / "source" / "hyper-kvasir-video-metadata.csv"
    if not archive.exists() or not metadata.exists():
        raise FileNotFoundError("Raw root must contain source/hyper-kvasir-videos.zip and source/hyper-kvasir-video-metadata.csv")
    if metadata.stat().st_size == 0 or sha256_file(metadata) != config.SOURCE_METADATA_SHA256:
        raise ValueError("HyperKvasir metadata SHA-256 differs from the pinned source")
    if archive.stat().st_size != config.SOURCE_ARCHIVE_BYTES:
        raise ValueError("HyperKvasir archive byte size differs from the pinned source")
    return archive, metadata


def generate(*, raw_root: Path, output_root: Path, commit: str, num_samples: int | None = None,
             ordinals: list[int] | None = None, verify_hashes: bool = True) -> dict[str, object]:
    archive, metadata_path = _raw_paths(raw_root)
    with zipfile.ZipFile(archive) as catalog_zip:
        sources = load_catalog(metadata_path, catalog_zip)
    units = expand_data_units(sources)
    requested = list(range(len(units))) if ordinals is None else list(ordinals)
    if num_samples is not None and num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if num_samples is not None:
        requested = requested[:num_samples]
    if len(requested) != len(set(requested)):
        raise ValueError("requested ordinals must be unique")
    if any(index < 0 or index >= len(units) for index in requested):
        raise ValueError("requested ordinal outside frozen data-unit census")
    archive_sha = sha256_file(archive) if verify_hashes else "unverified"
    if verify_hashes and archive_sha != config.SOURCE_ARCHIVE_SHA256:
        raise ValueError("HyperKvasir archive SHA-256 differs from the pinned source")
    results = {"written": 0, "skipped": 0}
    with zipfile.ZipFile(archive) as zf:
        for ordinal in requested:
            unit = units[ordinal]
            source_candidate = unit.source
            member = archive_member_for(zf, source_candidate.filename)
            with tempfile.TemporaryDirectory(prefix="task499-video-") as temp_dir:
                extracted = Path(temp_dir) / Path(member).name
                with zf.open(member) as source, extracted.open("wb") as destination:
                    while True:
                        block = source.read(8 * 1024 * 1024)
                        if not block:
                            break
                        destination.write(block)
                frames, timing = decode_selected(extracted, unit.temporal_view)
                input_frames = [frame for frame in frames]
                complete_end_seconds = (
                    0.0
                    if int(timing["source_frames"]) <= 1
                    else (int(timing["source_frames"]) - 1) / float(timing["source_fps"])
                )
                selected_start_seconds = int(timing["selected_start_frame"]) / float(timing["source_fps"])
                selected_end_seconds = int(timing["selected_end_frame"]) / float(timing["source_fps"])
                target_frames = [
                    annotate(
                        frame,
                        unit,
                        selected_start_seconds,
                        selected_end_seconds,
                        complete_end_seconds,
                    )
                    for frame in frames
                ]
                with tempfile.TemporaryDirectory(prefix="task499-sample-") as sample_temp:
                    sample_dir = Path(sample_temp)
                    input_path = sample_dir / "input_video.mp4"
                    target_path = sample_dir / "target_video.mp4"
                    encode(input_frames, input_path, float(timing["output_fps"]))
                    encode(target_frames, target_path, float(timing["output_fps"]))
                    source = {
                        "dataset": config.SOURCE_DATASET,
                        "split": "all-annotated-videos",
                        "sample_id": Path(source_candidate.filename).stem,
                        "uri": f"{config.RAW_S3_URI}source/hyper-kvasir-videos.zip#{member}",
                    }
                    optional = {
                        "finding": source_candidate.finding,
                        "anatomy_location": source_candidate.location,
                        "temporal_view": unit.temporal_view,
                        "source_catalog_ordinal": source_candidate.ordinal,
                        "selected_source_interval_seconds": [
                            round(selected_start_seconds, 6),
                            round(selected_end_seconds, 6),
                        ],
                        "original_complete_interval_seconds": [0.0, round(complete_end_seconds, 6)],
                        "source_frame_count": int(timing["source_frames"]),
                        "source_fps": float(timing["source_fps"]),
                        "selected_frame_indices": [int(value) for value in timing["selected_frame_indices"]],
                    }
                    sample = TaskSample(
                        sample_id=unit.sample_id,
                        input_video=input_path,
                        target_video=target_path,
                        prompt=config.prompt_for(
                            source_candidate.finding,
                            source_candidate.location,
                            unit.temporal_view,
                            selected_start_seconds,
                            selected_end_seconds,
                            complete_end_seconds,
                        ),
                        task={"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"},
                        source=source,
                        pipeline={"name": config.TASK_NAME, "version": config.PIPELINE_VERSION, "commit": commit},
                        optional=optional,
                    )
                    status, _ = write_sample(sample, output_root)
                    results[status] = int(results[status]) + 1
    results.update({
        "source_video_count": len(sources),
        "candidate_count": len(units),
        "technical_metadata_match_count": config.EXPECTED_TECHNICAL_ID_MATCHES,
        "requested_count": len(requested),
        "archive_sha256": archive_sha,
    })
    return results
