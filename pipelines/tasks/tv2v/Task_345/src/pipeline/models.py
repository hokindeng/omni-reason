"""Typed, serializable Task 345 source and candidate identities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG, PROMPT_PREFIX


@dataclass(frozen=True)
class SourceVideo:
    video_id: str
    relative_path: str
    size_bytes: int
    sha256: str
    container_format: str
    codec_name: str
    pixel_format: str
    width: int
    height: int
    fps_numerator: int
    fps_denominator: int
    num_frames: int
    duration_seconds: float
    audio_streams: int
    complete_decode: bool
    pts_strictly_monotonic: bool

    @property
    def fps(self) -> float:
        return self.fps_numerator / self.fps_denominator

    def validate(self) -> None:
        expected_names = {f"Source_Quality_Videos/{self.video_id}.mp4"}
        if (
            not self.video_id.startswith("v_")
            or Path(self.video_id).name != self.video_id
            or self.relative_path not in expected_names
            or self.size_bytes <= 0
            or len(self.sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.sha256)
            or not self.container_format
            or not self.codec_name
            or not self.pixel_format
            or self.width <= 0
            or self.height <= 0
            or self.fps_numerator <= 0
            or self.fps_denominator <= 0
            or self.num_frames <= 0
            or not math.isfinite(self.duration_seconds)
            or self.duration_seconds <= 0
            or self.audio_streams < 0
            or not self.complete_decode
            or not self.pts_strictly_monotonic
        ):
            raise ValueError(f"invalid source-video record: {self.video_id}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "video_id": self.video_id,
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "container_format": self.container_format,
            "codec_name": self.codec_name,
            "pixel_format": self.pixel_format,
            "width": self.width,
            "height": self.height,
            "fps_numerator": self.fps_numerator,
            "fps_denominator": self.fps_denominator,
            "num_frames": self.num_frames,
            "duration_seconds": self.duration_seconds,
            "audio_streams": self.audio_streams,
            "complete_decode": self.complete_decode,
            "pts_strictly_monotonic": self.pts_strictly_monotonic,
        }

    @classmethod
    def from_dict(cls, value: Any) -> SourceVideo:
        if not isinstance(value, dict):
            raise TypeError("source-video record must be an object")
        expected = {
            "video_id",
            "relative_path",
            "size_bytes",
            "sha256",
            "container_format",
            "codec_name",
            "pixel_format",
            "width",
            "height",
            "fps_numerator",
            "fps_denominator",
            "num_frames",
            "duration_seconds",
            "audio_streams",
            "complete_decode",
            "pts_strictly_monotonic",
        }
        if set(value) != expected:
            raise ValueError("source-video record has unexpected fields")
        if not isinstance(value["complete_decode"], bool) or not isinstance(
            value["pts_strictly_monotonic"], bool
        ):
            raise TypeError("source-video decode flags must be booleans")
        record = cls(
            video_id=str(value["video_id"]),
            relative_path=str(value["relative_path"]),
            size_bytes=int(value["size_bytes"]),
            sha256=str(value["sha256"]),
            container_format=str(value["container_format"]),
            codec_name=str(value["codec_name"]),
            pixel_format=str(value["pixel_format"]),
            width=int(value["width"]),
            height=int(value["height"]),
            fps_numerator=int(value["fps_numerator"]),
            fps_denominator=int(value["fps_denominator"]),
            num_frames=int(value["num_frames"]),
            duration_seconds=float(value["duration_seconds"]),
            audio_streams=int(value["audio_streams"]),
            complete_decode=value["complete_decode"],
            pts_strictly_monotonic=value["pts_strictly_monotonic"],
        )
        record.validate()
        return record


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    video_id: str
    annotation_index: int
    sentence: str
    prompt: str
    annotation_start_seconds: float
    annotation_stop_seconds: float
    annotation_duration_seconds: float
    start_frame: int
    stop_frame_exclusive: int
    annotation_file: str
    annotation_sha256: str
    source: SourceVideo
    source_s3_key: str
    source_s3_version_id: str
    source_upstream_url: str
    source_upstream_revision: str

    @property
    def sample_id(self) -> str:
        return (
            "Task_345_activitynet_caption_guided_event_clip_extraction_"
            f"{self.index:09d}"
        )

    @property
    def source_sample_id(self) -> str:
        return f"{self.split}:{self.video_id}:{self.annotation_index:03d}"

    @property
    def target_num_frames(self) -> int:
        return self.stop_frame_exclusive - self.start_frame

    @property
    def input_num_frames(self) -> int:
        numerator = (
            self.source.num_frames
            * DEFAULT_CONFIG.output_fps
            * self.source.fps_denominator
        )
        return (numerator + self.source.fps_numerator - 1) // self.source.fps_numerator

    def source_frame_for_output(self, output_frame: int) -> int:
        if output_frame < 0:
            raise ValueError("output frame must be non-negative")
        return (
            output_frame * self.source.fps_numerator
            // (DEFAULT_CONFIG.output_fps * self.source.fps_denominator)
        )

    @property
    def target_duration_seconds(self) -> float:
        return self.target_num_frames / DEFAULT_CONFIG.output_fps

    def validate(self) -> None:
        if (
            self.index < 0
            or self.split not in {"train", "val_1", "val_2"}
            or self.video_id != self.source.video_id
            or self.annotation_index < 0
            or not self.sentence
            or not self.prompt
            or self.prompt != PROMPT_PREFIX + self.sentence
            or self.prompt.endswith("\n")
            or not all(
                math.isfinite(value)
                for value in (
                    self.annotation_start_seconds,
                    self.annotation_stop_seconds,
                    self.annotation_duration_seconds,
                )
            )
            or self.annotation_start_seconds < 0
            or self.annotation_stop_seconds <= self.annotation_start_seconds
            or self.annotation_duration_seconds <= 0
            or self.start_frame < 0
            or self.stop_frame_exclusive <= self.start_frame
            or self.stop_frame_exclusive > self.input_num_frames
            or self.source_frame_for_output(self.stop_frame_exclusive - 1)
            >= self.source.num_frames
            or self.annotation_file != f"{self.split}.json"
            or len(self.annotation_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.annotation_sha256)
            or not self.source_s3_key.startswith(
                "raw/taxonomy/Task_345_activitynet_caption_guided_event_clip_extraction_data-pipeline/"
                "upstream/source-quality-mirror/"
            )
            or not self.source_s3_version_id
            or not self.source_upstream_url.startswith("https://")
            or len(self.source_upstream_revision) != 40
        ):
            raise ValueError(f"invalid candidate record: {self.index}")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "index": self.index,
            "sample_id": self.sample_id,
            "split": self.split,
            "video_id": self.video_id,
            "annotation_index": self.annotation_index,
            "sentence": self.sentence,
            "prompt": self.prompt,
            "annotation_start_seconds": self.annotation_start_seconds,
            "annotation_stop_seconds": self.annotation_stop_seconds,
            "annotation_duration_seconds": self.annotation_duration_seconds,
            "start_frame": self.start_frame,
            "stop_frame_exclusive": self.stop_frame_exclusive,
            "annotation_file": self.annotation_file,
            "annotation_sha256": self.annotation_sha256,
            "source": self.source.to_dict(),
            "source_s3_key": self.source_s3_key,
            "source_s3_version_id": self.source_s3_version_id,
            "source_upstream_url": self.source_upstream_url,
            "source_upstream_revision": self.source_upstream_revision,
        }

    @classmethod
    def from_dict(cls, value: Any) -> Candidate:
        if not isinstance(value, dict):
            raise TypeError("candidate record must be an object")
        expected = {
            "index",
            "sample_id",
            "split",
            "video_id",
            "annotation_index",
            "sentence",
            "prompt",
            "annotation_start_seconds",
            "annotation_stop_seconds",
            "annotation_duration_seconds",
            "start_frame",
            "stop_frame_exclusive",
            "annotation_file",
            "annotation_sha256",
            "source",
            "source_s3_key",
            "source_s3_version_id",
            "source_upstream_url",
            "source_upstream_revision",
        }
        if set(value) != expected:
            raise ValueError("candidate record has unexpected fields")
        candidate = cls(
            index=int(value["index"]),
            split=str(value["split"]),
            video_id=str(value["video_id"]),
            annotation_index=int(value["annotation_index"]),
            sentence=str(value["sentence"]),
            prompt=str(value["prompt"]),
            annotation_start_seconds=float(value["annotation_start_seconds"]),
            annotation_stop_seconds=float(value["annotation_stop_seconds"]),
            annotation_duration_seconds=float(value["annotation_duration_seconds"]),
            start_frame=int(value["start_frame"]),
            stop_frame_exclusive=int(value["stop_frame_exclusive"]),
            annotation_file=str(value["annotation_file"]),
            annotation_sha256=str(value["annotation_sha256"]),
            source=SourceVideo.from_dict(value["source"]),
            source_s3_key=str(value["source_s3_key"]),
            source_s3_version_id=str(value["source_s3_version_id"]),
            source_upstream_url=str(value["source_upstream_url"]),
            source_upstream_revision=str(value["source_upstream_revision"]),
        )
        if value["sample_id"] != candidate.sample_id:
            raise ValueError("candidate sample ID is not deterministic")
        candidate.validate()
        return candidate
