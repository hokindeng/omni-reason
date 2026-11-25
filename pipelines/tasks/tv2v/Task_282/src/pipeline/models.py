"""Typed one-action-clip candidates for Task 282."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .config import PipelineConfig


@dataclass(frozen=True)
class ActionClip:
    narration_id: str
    narration_timestamp: str | None
    start_timestamp: str
    stop_timestamp: str
    start_seconds: float
    stop_seconds: float
    start_frame: int
    stop_frame: int
    narration: str
    verb: str
    verb_class: int
    noun: str
    noun_class: int
    all_nouns: tuple[str, ...]
    all_noun_classes: tuple[int, ...]

    def inventory_record(self) -> dict[str, Any]:
        return {
            "narration_id": self.narration_id,
            "narration_timestamp": self.narration_timestamp,
            "start_timestamp": self.start_timestamp,
            "stop_timestamp": self.stop_timestamp,
            "start_seconds": self.start_seconds,
            "stop_seconds": self.stop_seconds,
            "start_frame": self.start_frame,
            "stop_frame": self.stop_frame,
            "narration": self.narration,
            "verb": self.verb,
            "verb_class": self.verb_class,
            "noun": self.noun,
            "noun_class": self.noun_class,
            "all_nouns": list(self.all_nouns),
            "all_noun_classes": list(self.all_noun_classes),
        }

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> ActionClip:
        expected = {
            "narration_id",
            "narration_timestamp",
            "start_timestamp",
            "stop_timestamp",
            "start_seconds",
            "stop_seconds",
            "start_frame",
            "stop_frame",
            "narration",
            "verb",
            "verb_class",
            "noun",
            "noun_class",
            "all_nouns",
            "all_noun_classes",
        }
        if set(value) != expected:
            raise ValueError("action clip inventory record has unexpected fields")
        clip = cls(
            narration_id=str(value["narration_id"]),
            narration_timestamp=(
                str(value["narration_timestamp"])
                if value["narration_timestamp"] is not None
                else None
            ),
            start_timestamp=str(value["start_timestamp"]),
            stop_timestamp=str(value["stop_timestamp"]),
            start_seconds=float(value["start_seconds"]),
            stop_seconds=float(value["stop_seconds"]),
            start_frame=int(value["start_frame"]),
            stop_frame=int(value["stop_frame"]),
            narration=str(value["narration"]),
            verb=str(value["verb"]),
            verb_class=int(value["verb_class"]),
            noun=str(value["noun"]),
            noun_class=int(value["noun_class"]),
            all_nouns=tuple(str(item) for item in value["all_nouns"]),
            all_noun_classes=tuple(int(item) for item in value["all_noun_classes"]),
        )
        if (
            not clip.narration_id
            or not clip.narration
            or clip.stop_seconds <= clip.start_seconds
            or clip.start_frame < 0
            or clip.stop_frame <= clip.start_frame
            or len(clip.all_nouns) != len(clip.all_noun_classes)
        ):
            raise ValueError("action clip inventory record is invalid")
        return clip


@dataclass(frozen=True)
class Candidate:
    index: int
    split: str
    participant_id: str
    video_id: str
    clip_index_in_video: int
    window_start_seconds: float
    window_stop_seconds: float
    window_start_policy: str
    clip_retention_policy: str
    retained_clip_stop_seconds: float
    retained_action_frames: int
    padding_before_seconds: float
    padding_after_seconds: float
    action_clip: ActionClip
    manifest_duration_seconds: float
    manifest_fps: float
    manifest_width: int
    manifest_height: int
    annotation_file: str
    annotation_sha256: str
    video_info_sha256: str

    @property
    def sample_id(self) -> str:
        return f"Task_282_action_prediction_overlay_{self.index:09d}"

    @property
    def action_clip_count(self) -> int:
        return 1

    @property
    def action_clips(self) -> tuple[ActionClip, ...]:
        """Compatibility tuple for the one-event video renderer."""
        return (self.action_clip,)

    @property
    def input_duration_seconds(self) -> float:
        return self.window_stop_seconds - self.window_start_seconds

    def normalized_action_frame_count(self, config: PipelineConfig) -> int:
        return max(
            1,
            round(
                (self.action_clip.stop_seconds - self.action_clip.start_seconds)
                * config.output_fps
            ),
        )

    def normalized_input_frame_count(self, config: PipelineConfig) -> int:
        return max(1, round(self.input_duration_seconds * config.output_fps))

    def expected_retained_action_frame_count(self, config: PipelineConfig) -> int:
        return min(
            self.normalized_action_frame_count(config),
            config.maximum_retained_clip_frames,
        )

    def source_uri(self, config: PipelineConfig) -> str:
        return f"{config.raw_s3_prefix}{self.participant_id}/videos/{self.video_id}.MP4"

    def output_duration_seconds(self, config: PipelineConfig) -> float:
        return self.normalized_input_frame_count(config) / config.output_fps + (
            config.freeze_seconds
        )

    def inventory_record(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "sample_id": self.sample_id,
            "split": self.split,
            "participant_id": self.participant_id,
            "video_id": self.video_id,
            "clip_index_in_video": self.clip_index_in_video,
            "window_start_seconds": self.window_start_seconds,
            "window_stop_seconds": self.window_stop_seconds,
            "window_start_policy": self.window_start_policy,
            "clip_retention_policy": self.clip_retention_policy,
            "retained_clip_stop_seconds": self.retained_clip_stop_seconds,
            "retained_action_frames": self.retained_action_frames,
            "padding_before_seconds": self.padding_before_seconds,
            "padding_after_seconds": self.padding_after_seconds,
            "action_clip_count": self.action_clip_count,
            "action_clip": self.action_clip.inventory_record(),
            "manifest_duration_seconds": self.manifest_duration_seconds,
            "manifest_fps": self.manifest_fps,
            "manifest_width": self.manifest_width,
            "manifest_height": self.manifest_height,
            "annotation_file": self.annotation_file,
            "annotation_sha256": self.annotation_sha256,
            "video_info_sha256": self.video_info_sha256,
        }

    @classmethod
    def from_record(cls, value: Mapping[str, Any]) -> Candidate:
        expected = {
            "index",
            "sample_id",
            "split",
            "participant_id",
            "video_id",
            "clip_index_in_video",
            "window_start_seconds",
            "window_stop_seconds",
            "window_start_policy",
            "clip_retention_policy",
            "retained_clip_stop_seconds",
            "retained_action_frames",
            "padding_before_seconds",
            "padding_after_seconds",
            "action_clip_count",
            "action_clip",
            "manifest_duration_seconds",
            "manifest_fps",
            "manifest_width",
            "manifest_height",
            "annotation_file",
            "annotation_sha256",
            "video_info_sha256",
        }
        if set(value) != expected:
            raise ValueError("candidate inventory record has unexpected fields")
        candidate = cls(
            index=int(value["index"]),
            split=str(value["split"]),
            participant_id=str(value["participant_id"]),
            video_id=str(value["video_id"]),
            clip_index_in_video=int(value["clip_index_in_video"]),
            window_start_seconds=float(value["window_start_seconds"]),
            window_stop_seconds=float(value["window_stop_seconds"]),
            window_start_policy=str(value["window_start_policy"]),
            clip_retention_policy=str(value["clip_retention_policy"]),
            retained_clip_stop_seconds=float(value["retained_clip_stop_seconds"]),
            retained_action_frames=int(value["retained_action_frames"]),
            padding_before_seconds=float(value["padding_before_seconds"]),
            padding_after_seconds=float(value["padding_after_seconds"]),
            action_clip=ActionClip.from_record(value["action_clip"]),
            manifest_duration_seconds=float(value["manifest_duration_seconds"]),
            manifest_fps=float(value["manifest_fps"]),
            manifest_width=int(value["manifest_width"]),
            manifest_height=int(value["manifest_height"]),
            annotation_file=str(value["annotation_file"]),
            annotation_sha256=str(value["annotation_sha256"]),
            video_info_sha256=str(value["video_info_sha256"]),
        )
        if value["sample_id"] != candidate.sample_id:
            raise ValueError(
                "candidate sample_id does not match its deterministic index"
            )
        if value["action_clip_count"] != candidate.action_clip_count:
            raise ValueError("candidate action clip count mismatch")
        if candidate.split not in {"train", "validation"}:
            raise ValueError("candidate split is not formal")
        if not candidate.video_id.startswith(candidate.participant_id + "_"):
            raise ValueError("candidate participant/video identity mismatch")
        if not candidate.action_clip.narration_id.startswith(candidate.video_id + "_"):
            raise ValueError("candidate action/video identity mismatch")
        if candidate.clip_index_in_video < 0:
            raise ValueError("candidate clip index is negative")
        if not 0 <= candidate.window_start_seconds < candidate.window_stop_seconds:
            raise ValueError("candidate source window is invalid")
        if (
            candidate.window_start_seconds > candidate.action_clip.start_seconds
            or candidate.retained_clip_stop_seconds
            <= candidate.action_clip.start_seconds
            or candidate.retained_clip_stop_seconds
            > candidate.action_clip.stop_seconds + 1e-6
            or candidate.window_stop_seconds
            < candidate.retained_clip_stop_seconds - 1e-6
            or candidate.retained_action_frames <= 0
        ):
            raise ValueError(
                "candidate source window excludes its retained clip segment"
            )
        expected_padding_before = (
            candidate.action_clip.start_seconds - candidate.window_start_seconds
        )
        expected_padding_after = (
            candidate.window_stop_seconds - candidate.retained_clip_stop_seconds
        )
        if (
            candidate.padding_before_seconds < 0
            or candidate.padding_after_seconds < 0
            or abs(candidate.padding_before_seconds - expected_padding_before) > 1e-6
            or abs(candidate.padding_after_seconds - expected_padding_after) > 1e-6
        ):
            raise ValueError("candidate source padding facts are inconsistent")
        if (
            candidate.window_stop_seconds
            > max(
                candidate.manifest_duration_seconds,
                candidate.action_clip.stop_seconds,
            )
            + 1e-6
        ):
            raise ValueError("candidate source window exceeds the video manifest")
        if candidate.window_start_policy not in {
            "pre-action-context-to-81",
            "source-start-shifted-context-to-81",
        }:
            raise ValueError("candidate source window policy is unsupported")
        if candidate.clip_retention_policy not in {
            "complete-clip",
            "first-40-normalized-frames",
        }:
            raise ValueError("candidate clip retention policy is unsupported")
        return candidate
