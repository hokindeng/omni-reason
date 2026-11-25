"""Task_238 deterministic source-to-four-file pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

from core.base import (
    TaskSample,
    canonical_fingerprint,
    validate_sample,
    video_metadata,
    write_sample,
)
from .config import (
    FINAL_HOLD_FRAMES,
    INPUT_KEYFRAME_STRIDE_FRAMES,
    LINE_THICKNESS,
    MANIFEST_URI,
    PADDING,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PROMPT,
    TASK_ID,
    TASK_NAME,
)
from .render import render_pair, validate_pair
from .source import derived_split, load_manifest


class Task238Pipeline:
    def __init__(self, manifest: Path, output: Path, *, commit: str):
        self.manifest = manifest
        self.output = output
        self.commit = commit

    def generate_one(self, index: int, record: dict) -> Path:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            input_video = temporary / "input_video.mp4"
            target_video = temporary / "target_video.mp4"
            render_facts = render_pair(record, input_video, target_video)
            validate_pair(input_video, target_video)
            input_media = video_metadata(input_video)
            target_media = video_metadata(target_video)
            stroke_count = len(record["drawing"])
            point_count = sum(len(stroke[0]) for stroke in record["drawing"])
            optional = {
                "category": record["word"],
                "recognized": True,
                "stroke_count": stroke_count,
                "point_count": point_count,
                "source_duration_ms": render_facts["source_duration_ms"],
                "drawing_frame_count": render_facts["drawing_frame_count"],
                "drawing_start_frame": render_facts["drawing_start_frame"],
                "final_hold_frames": FINAL_HOLD_FRAMES,
                "input_temporal_mode": "start_cued_six_frame_stride_step_hold",
                "target_temporal_mode": "continuous_interpolation_after_start_cue",
                "input_start_cue_frames": render_facts["input_start_cue_frames"],
                "input_start_point_xy": render_facts["input_start_point_xy"],
                "input_keyframe_stride_frames": INPUT_KEYFRAME_STRIDE_FRAMES,
                "input_keyframe_count": render_facts["input_keyframe_count"],
                "input_keyframe_indices": render_facts["input_keyframe_indices"],
                "selection_score_sha256": record["selection_score_sha256"],
                "selection_rank_in_category": int(record["selection_rank_in_category"]),
                "stroke_frame_ranges": render_facts["stroke_frame_ranges"],
                "render_padding_pixels": PADDING,
                "render_line_thickness_pixels": LINE_THICKNESS,
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {
                    "dataset": "Google Quick, Draw! raw moderated dataset",
                    "split": derived_split(record["key_id"]),
                    "sample_id": record["key_id"],
                    "uri": f"{MANIFEST_URI}#key_id={record['key_id']}",
                },
                "media": {
                    "input": {"file": "input_video.mp4", **input_media},
                    "target": {"file": "target_video.mp4", **target_media},
                },
                "pipeline": {
                    "name": PIPELINE_NAME,
                    "version": PIPELINE_VERSION,
                    "commit": self.commit,
                },
                "optional": optional,
                "identity": {"sample_fingerprint": ""},
            }
            metadata["identity"]["sample_fingerprint"] = canonical_fingerprint(metadata)
            destination, skipped = write_sample(
                TaskSample(sample_id, input_video, target_video, PROMPT, metadata), self.output
            )
            if skipped:
                raise RuntimeError(f"unexpected existing sample: {sample_id}")
            validate_pair(destination / "input_video.mp4", destination / "target_video.mp4")
            return destination

    def run(
        self, num_samples: int | None = None, source_ids: list[str] | None = None
    ) -> dict[str, int]:
        records = load_manifest(self.manifest)
        indexed = list(enumerate(records))
        if num_samples is not None and source_ids:
            raise ValueError("--num-samples and --source-ids are mutually exclusive")
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("--num-samples must be positive")
            indexed = indexed[:num_samples]
        elif source_ids:
            if len(source_ids) != len(set(source_ids)):
                raise ValueError("duplicate --source-ids")
            index_by_id = {record["key_id"]: index for index, record in indexed}
            missing = sorted(set(source_ids) - set(index_by_id))
            if missing:
                raise ValueError(f"unknown source IDs: {missing}")
            indexed = [
                (index_by_id[source_id], records[index_by_id[source_id]])
                for source_id in source_ids
            ]
        counts = {"processed": 0, "skipped": 0, "failed": 0}
        for index, record in indexed:
            destination = self.output / f"{TASK_ID}_{TASK_NAME}_{index:09d}"
            if destination.exists():
                validate_sample(destination, self.commit)
                validate_pair(destination / "input_video.mp4", destination / "target_video.mp4")
                counts["skipped"] += 1
                continue
            try:
                self.generate_one(index, record)
                counts["processed"] += 1
            except Exception:
                counts["failed"] += 1
                raise
        return counts
