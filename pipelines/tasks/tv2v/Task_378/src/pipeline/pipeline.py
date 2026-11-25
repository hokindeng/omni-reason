from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

from core.base import TaskSample, validate_sample, write_sample

from .config import (
    CRF_LADDER,
    DATASET_NAME,
    DATASET_REVISION,
    MAX_SEGMENT_DURATION_SEC,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    SEGMENT_FRAMES,
    SEGMENTATION_MODE,
    TASK_ID,
    TASK_MODALITY,
    TASK_NAME,
)
from .media import (
    DecodedTimeline,
    audit_pair,
    encode_input,
    make_target_segment,
    probe_decoded_timeline,
)
from .segmentation import SegmentPlan, plan_b
from .source import Candidate, file_sha256, resolve_source


def crf_for(segment_identity: str) -> int:
    slot = hashlib.sha256(segment_identity.encode("utf-8")).digest()[0] % len(
        CRF_LADDER
    )
    return CRF_LADDER[slot]


def _task() -> dict[str, Any]:
    return {"id": TASK_ID, "name": TASK_NAME, "modality": TASK_MODALITY}


def _segment_time_bounds(
    timeline: DecodedTimeline, segment: SegmentPlan
) -> tuple[float, float, float, float]:
    relative_start = (
        timeline.frame_timestamps[segment.start_frame] - timeline.start_seconds
    )
    if segment.end_frame < timeline.num_frames:
        relative_end = (
            timeline.frame_timestamps[segment.end_frame] - timeline.start_seconds
        )
    else:
        relative_end = timeline.end_seconds - timeline.start_seconds
    duration = relative_end - relative_start
    if duration <= 0:
        raise ValueError("non-positive segment duration")
    if duration > MAX_SEGMENT_DURATION_SEC:
        raise ValueError(
            f"Mode B segment lasts {duration:.6f}s (> {MAX_SEGMENT_DURATION_SEC}s); "
            "the low-frame-rate source requires a user-selected semantic cut"
        )
    return (
        relative_start,
        relative_end,
        duration,
        timeline.end_seconds - timeline.start_seconds,
    )


def generate_segment(
    candidate: Candidate,
    segment: SegmentPlan,
    timeline: DecodedTimeline,
    source_root: Path,
    output_root: Path,
    pipeline_commit: str,
) -> dict[str, Any]:
    source_path = resolve_source(source_root, candidate)
    sample_id = candidate.segment_sample_id(segment.index)
    crf = crf_for(sample_id)
    relative_start, relative_end, segment_duration, source_duration = (
        _segment_time_bounds(timeline, segment)
    )
    scratch = Path(tempfile.mkdtemp(prefix=f".{sample_id}."))
    try:
        target = scratch / "target_video.mp4"
        degraded = scratch / "input_video.mp4"
        make_target_segment(
            source_path,
            target,
            segment.start_frame,
            segment.end_frame,
        )
        encode_input(target, degraded, crf)
        pair = audit_pair(degraded, target)
        if pair.num_frames != segment.num_frames:
            raise ValueError(
                f"decoded segment frame mismatch: planned {segment.num_frames}, "
                f"observed {pair.num_frames}"
            )
        source = {
            "dataset": DATASET_NAME,
            "split": candidate.split,
            "sample_id": (
                f"{candidate.clip_id}:frames_{segment.start_frame:06d}-"
                f"{segment.end_frame:06d}"
            ),
            "uri": candidate.source_uri,
        }
        optional = {
            "source_binding": {
                "dataset_revision": DATASET_REVISION,
                "sha256": candidate.source_sha256,
                "bytes": candidate.source_bytes,
                "video_id": candidate.video_id,
                "clip_path": candidate.clip_path,
                "start_sec": candidate.start_sec,
                "end_sec": candidate.end_sec,
                "actual_decoded_frames": timeline.num_frames,
                "actual_decoded_duration_sec": round(source_duration, 9),
            },
            "selection": {
                "ordinal": candidate.ordinal,
                "one_clip_per_video_id": True,
                "pdq_group_id": candidate.pdq_group_id,
                "pdq_group_size": candidate.pdq_group_size,
                "cosmos_group_id": candidate.cosmos_group_id,
                "cosmos_group_size": candidate.cosmos_group_size,
                "quality_scores": {
                    "motion": candidate.motion_score,
                    "optical": candidate.optical_score,
                    "aesthetic": candidate.aesthetic_score,
                    "text": candidate.text_score,
                },
                "tags": {
                    "domain": candidate.tag_domain,
                    "scene": candidate.tag_scene,
                    "subjects": list(candidate.tag_subjects),
                    "actions": list(candidate.tag_actions),
                    "style": candidate.tag_style,
                },
            },
            "segmentation": {
                "mode": SEGMENTATION_MODE,
                "nominal_segment_frames": SEGMENT_FRAMES,
                "segment_index": segment.index,
                "source_frame_start": segment.start_frame,
                "source_frame_end_exclusive": segment.end_frame,
                "segment_frames": segment.num_frames,
                "source_time_start_sec": round(relative_start, 9),
                "source_time_end_sec": round(relative_end, 9),
                "segment_duration_sec": round(segment_duration, 9),
                "tail_merged_into_previous": segment.tail_merged,
                "coverage": "continuous_non_overlapping_complete_source",
            },
            "target_derivation": {
                "operation": "frame_exact_lossless_h264_normalization",
                "encoder": "libx264",
                "crf": 0,
                "pixel_format": "yuv420p",
                "audio_removed": True,
            },
            "degradation": {
                "type": "h264_recompression",
                "encoder": "libx264",
                "preset": "medium",
                "crf": crf,
                "pixel_format": "yuv420p",
                "gop_frames": SEGMENT_FRAMES,
                "scene_cut": False,
                "decoded_psnr_db": round(pair.psnr_db, 6),
                "decoded_ssim": round(pair.ssim, 6),
            },
            "alignment": {
                "complete_source_clip": segment.start_frame == 0
                and segment.end_frame == timeline.num_frames,
                "complete_source_segment": True,
                "width": pair.width,
                "height": pair.height,
                "fps": pair.fps,
                "num_frames": pair.num_frames,
                "input_codec": pair.input_codec,
                "target_codec": pair.target_codec,
                "input_pixel_format": pair.input_pixel_format,
                "target_pixel_format": pair.target_pixel_format,
            },
        }
        sample = TaskSample(
            sample_id=sample_id,
            input_video=degraded,
            target_video=target,
            prompt=PROMPT,
            task=_task(),
            source=source,
            pipeline={
                "name": PIPELINE_NAME,
                "version": PIPELINE_VERSION,
                "commit": pipeline_commit,
            },
            optional=optional,
        )
        disposition, destination = write_sample(sample, output_root)
        metadata = validate_sample(destination, pipeline_commit, sample_id)
        return {
            "sample_id": sample_id,
            "ordinal": candidate.ordinal,
            "segment_index": segment.index,
            "source_frame_start": segment.start_frame,
            "source_frame_end_exclusive": segment.end_frame,
            "segment_frames": segment.num_frames,
            "tail_merged_into_previous": segment.tail_merged,
            "source_sha256": candidate.source_sha256,
            "disposition": disposition,
            "input_sha256": file_sha256(destination / "input_video.mp4"),
            "target_sha256": file_sha256(destination / "target_video.mp4"),
            "metadata_sha256": file_sha256(destination / "metadata.json"),
            "prompt_sha256": file_sha256(destination / "prompt.txt"),
            "decoded_psnr_db": metadata["optional"]["degradation"]["decoded_psnr_db"],
            "decoded_ssim": metadata["optional"]["degradation"]["decoded_ssim"],
        }
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def generate_many(
    candidates: Iterable[Candidate],
    source_root: Path,
    output_root: Path,
    pipeline_commit: str,
) -> dict[str, list[dict[str, Any]]]:
    samples: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for candidate in candidates:
        source_path = resolve_source(source_root, candidate)
        timeline = probe_decoded_timeline(source_path)
        segments = plan_b(timeline.num_frames)
        if not segments:
            sources.append(
                {
                    "ordinal": candidate.ordinal,
                    "clip_id": candidate.clip_id,
                    "actual_decoded_frames": timeline.num_frames,
                    "status": "excluded",
                    "reason": "fewer_than_10_decoded_frames",
                    "segment_count": 0,
                }
            )
            continue
        source_samples = [
            generate_segment(
                candidate,
                segment,
                timeline,
                source_root,
                output_root,
                pipeline_commit,
            )
            for segment in segments
        ]
        samples.extend(source_samples)
        sources.append(
            {
                "ordinal": candidate.ordinal,
                "clip_id": candidate.clip_id,
                "actual_decoded_frames": timeline.num_frames,
                "status": "accepted",
                "reason": None,
                "segment_count": len(source_samples),
                "segment_sample_ids": [item["sample_id"] for item in source_samples],
            }
        )
    return {"sources": sources, "samples": samples}
