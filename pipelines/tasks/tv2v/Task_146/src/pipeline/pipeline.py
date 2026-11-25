"""Task_146 deterministic complete-video generation."""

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
    ANNOTATIONS_URI,
    MANIFEST_URI,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
    VIDEOS_URI,
)
from .mapping import (
    action_color_mapping,
    mapped_prompt,
    validate_mapped_prompt,
    validate_sample_mapping,
)
from .render import allocate_rows, render, transcode
from .source import (
    download_s3,
    extract_video,
    load_annotations,
    load_video_ids,
    video_members,
)


def validate_frame_count_alignment(annotation_total: int, decoded_total: int) -> None:
    """Allow an unannotated media tail, but never silently truncate annotations."""
    if annotation_total > decoded_total + 1:
        raise ValueError(
            f"annotation/media frame-count mismatch: {annotation_total} != {decoded_total}"
        )


def validate_decoded_interval_bounds(segments: list[dict], decoded_total: int) -> None:
    """Reject every official interval that references a nonexistent decoded frame."""
    if decoded_total <= 0:
        raise ValueError("decoded media has no frames")
    if any(int(segment["frame_ids"][1]) >= decoded_total for segment in segments):
        raise ValueError("official action interval exceeds decoded source frames")


class Task146Pipeline:
    def __init__(
        self,
        manifest: Path,
        annotations: Path,
        videos: Path,
        output: Path,
        *,
        commit: str,
    ):
        self.manifest = manifest
        self.annotations = annotations
        self.videos = videos
        self.output = output
        self.commit = commit

    @staticmethod
    def download_raw(manifest: Path, annotations: Path, videos: Path) -> None:
        if not manifest.exists():
            download_s3(MANIFEST_URI, manifest)
        if not annotations.exists():
            download_s3(ANNOTATIONS_URI, annotations)
        if not videos.exists():
            download_s3(VIDEOS_URI, videos)

    @staticmethod
    def _validate_intervals(record: dict) -> list[dict]:
        total = int(record["metadata"]["num_frames"])
        segments = record["action_localisation"]
        if not segments:
            raise ValueError("candidate has no action intervals")
        for segment in segments:
            start, end = map(int, segment["frame_ids"])
            if not (0 <= start <= end < total):
                raise ValueError(f"invalid action interval: {start}, {end}, total={total}")
            if not str(segment["label"]) or int(segment["label_id"]) < 0:
                raise ValueError("invalid action label")
        return segments

    def generate_one(
        self, index: int, video_id: str, record: dict, member: str
    ) -> Path:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index:09d}"
        segments = self._validate_intervals(record)
        color_mapping = action_color_mapping(segments)
        prompt = mapped_prompt(color_mapping)
        validate_mapped_prompt(prompt, color_mapping)
        with tempfile.TemporaryDirectory(prefix=f"{sample_id}-") as temporary_name:
            temporary = Path(temporary_name)
            source = temporary / "source.mp4"
            extract_video(self.videos, member, source)
            input_video = temporary / "input_video.mp4"
            target_video = temporary / "target_video.mp4"
            transcode(source, input_video)
            input_media = video_metadata(input_video)
            decoded_total = int(input_media["num_frames"])
            annotation_total = int(record["metadata"]["num_frames"])
            validate_frame_count_alignment(annotation_total, decoded_total)
            validate_decoded_interval_bounds(segments, decoded_total)
            target_media = render(source, target_video, segments)
            if input_media != target_media:
                raise ValueError(f"input/target alignment mismatch: {video_id}")
            ordered, rows = allocate_rows(segments)
            optional = {
                "source_frame_count": input_media["num_frames"],
                "annotation_declared_frame_count": annotation_total,
                "annotation_media_frame_count_delta": annotation_total - decoded_total,
                "action_interval_count": len(segments),
                "timeline_row_count": rows,
                "interval_end_inclusive": True,
                "action_color_mapping": color_mapping,
                "action_intervals": [
                    {
                        "annotation_id": int(segment["id"]),
                        "label_id": int(segment["label_id"]),
                        "label": str(segment["label"]),
                        "start_frame": int(segment["frame_ids"][0]),
                        "end_frame": int(segment["frame_ids"][1]),
                        "row": int(segment["_row"]),
                    }
                    for segment in ordered
                ],
            }
            metadata = {
                "schema_version": "1.2",
                "sample_id": sample_id,
                "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
                "source": {
                    "dataset": "Perception Test",
                    "split": "train",
                    "sample_id": video_id,
                    "uri": f"{RAW_PREFIX}archives/train_videos.zip#{member}",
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
                TaskSample(sample_id, input_video, target_video, prompt, metadata), self.output
            )
            if skipped:
                raise RuntimeError(f"unexpected existing sample: {sample_id}")
            validate_sample_mapping(destination)
            return destination

    def run(
        self, num_samples: int | None = None, source_ids: list[str] | None = None
    ) -> dict[str, int]:
        ids = load_video_ids(self.manifest)
        annotations = load_annotations(self.annotations)
        members = video_members(self.videos)
        indexed = list(enumerate(ids))
        if num_samples is not None and source_ids:
            raise ValueError("--num-samples and --source-ids are mutually exclusive")
        if num_samples is not None:
            if num_samples <= 0:
                raise ValueError("--num-samples must be positive")
            indexed = indexed[:num_samples]
        elif source_ids:
            if len(source_ids) != len(set(source_ids)):
                raise ValueError("duplicate --source-ids")
            index_by_id = {video_id: index for index, video_id in indexed}
            missing = sorted(set(source_ids) - set(index_by_id))
            if missing:
                raise ValueError(f"unknown source IDs: {missing}")
            indexed = [(index_by_id[video_id], video_id) for video_id in source_ids]
        counts = {"processed": 0, "skipped": 0, "failed": 0}
        for index, video_id in indexed:
            destination = self.output / f"{TASK_ID}_{TASK_NAME}_{index:09d}"
            if destination.exists():
                validate_sample(destination, self.commit)
                validate_sample_mapping(destination)
                counts["skipped"] += 1
                continue
            if video_id not in annotations or video_id not in members:
                raise ValueError(f"missing source pair: {video_id}")
            try:
                self.generate_one(index, video_id, annotations[video_id], members[video_id])
                counts["processed"] += 1
            except Exception:
                counts["failed"] += 1
                raise
        return counts
