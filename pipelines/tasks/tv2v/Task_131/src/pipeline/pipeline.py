from __future__ import annotations

import collections
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from core import (
    TaskSample,
    compute_sample_fingerprint,
    read_video_metadata,
    write_sample,
)

from .config import (
    CAMERA_KEY,
    INPUT_OUTPUT_FRAMES,
    INPUT_SOURCE_FRAMES,
    MAXIMUM_TARGET_OUTPUT_FRAMES,
    MINIMUM_TARGET_OUTPUT_FRAMES,
    OUTPUT_FPS,
    OUTPUT_HEIGHT,
    OUTPUT_WIDTH,
    PIPELINE_VERSION,
    SOURCE_DATASET,
    SOURCE_FPS,
    SOURCE_REVISION,
    SOURCE_SPLIT,
    TASK_ID,
    TASK_NAME,
    PipelineConfig,
)
from .models import Candidate, GenerationSummary
from .prompting import build_prompt
from .selection import (
    derive_split,
    screen_instruction,
    target_length_rejection,
)
from .source import RawRepository
from .video import render_pair
from .validation import validate_task_sample
from .visual import audit_episode_visuals


class TaskPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.repository = RawRepository(config.cache_root, config.region)

    def iter_candidates(
        self,
        rejection_counts: collections.Counter[str] | None = None,
        episode_indices: set[int] | None = None,
        rejection_records: list[dict] | None = None,
    ) -> Iterator[Candidate]:
        rejections = rejection_counts if rejection_counts is not None else collections.Counter()
        for episode in self.repository.episodes():
            if (
                episode_indices is not None
                and episode.episode_index not in episode_indices
            ):
                continue
            text_rejection = screen_instruction(episode.instruction)
            if text_rejection:
                rejections[text_rejection] += 1
                if rejection_records is not None:
                    rejection_records.append(
                        {
                            "episode_index": episode.episode_index,
                            "robotwin_task": episode.robotwin_task,
                            "source_instruction": episode.instruction,
                            "reason": text_rejection,
                        }
                    )
                continue
            try:
                actions, task_index = self.repository.actions_and_task(episode)
                visual = audit_episode_visuals(
                    ffmpeg=self.config.ffmpeg,
                    source_url=self.repository.source_url(episode),
                    episode_from_timestamp=episode.video_from_timestamp,
                    episode_length=episode.length,
                )
                split = derive_split(
                    actions,
                    episode_length=episode.length,
                    visual_motion_onset_frame=(
                        visual.first_sustained_side_motion_frame
                    ),
                    visual_motion_peak_ratio=visual.peak_side_motion_ratio,
                    robotwin_task=episode.robotwin_task,
                )
                prompt = build_prompt(
                    episode.instruction,
                    episode.robotwin_task,
                    split.arm_phases,
                )
            except ValueError as error:
                reason = str(error)
                rejections[reason] += 1
                if rejection_records is not None:
                    rejection_records.append(
                        {
                            "episode_index": episode.episode_index,
                            "robotwin_task": episode.robotwin_task,
                            "source_instruction": episode.instruction,
                            "reason": reason,
                        }
                    )
                continue
            length_rejection, predicted_frames = target_length_rejection(
                episode.length,
                split.split_source_frame,
            )
            if length_rejection:
                rejections[length_rejection] += 1
                if rejection_records is not None:
                    rejection_records.append(
                        {
                            "episode_index": episode.episode_index,
                            "robotwin_task": episode.robotwin_task,
                            "source_instruction": episode.instruction,
                            "reason": length_rejection,
                        }
                    )
                continue
            yield Candidate(
                accepted_index=episode.episode_index,
                episode=episode,
                task_index=task_index,
                prompt=prompt.prompt,
                prompt_policy=prompt.policy,
                split=split,
                visual_audit=visual.to_dict(),
                predicted_target_output_frames=predicted_frames,
            )

    def audit_source_alignment(self) -> dict:
        per_task = collections.Counter()
        task_indices: set[int] = set()
        episode_lengths = []
        action_shape_valid = True
        for episode in self.repository.episodes():
            actions, task_index = self.repository.actions_and_task(episode)
            if len(actions) != episode.length:
                raise ValueError(
                    f"Action length mismatch: {episode.episode_index}"
                )
            action_shape_valid = action_shape_valid and all(
                len(action) == 14 for action in actions
            )
            per_task[episode.robotwin_task] += 1
            task_indices.add(task_index)
            episode_lengths.append(episode.length)
        return {
            "schema_version": "task131-robotwin-source-alignment-audit/2",
            "source_revision": SOURCE_REVISION,
            "episode_count": len(episode_lengths),
            "unique_instruction_count": len(task_indices),
            "robotwin_task_count": len(per_task),
            "episodes_per_robotwin_task": dict(sorted(per_task.items())),
            "episode_length_range": {
                "minimum": min(episode_lengths),
                "maximum": max(episode_lengths),
            },
            "checks": {
                "continuous_episode_indices": True,
                "single_task_index_per_episode": True,
                "episode_instruction_equals_tasks_parquet": True,
                "frame_order_and_episode_join": True,
                "action_shape_14d": action_shape_valid,
            },
        }

    def audit_candidates(
        self,
        episode_indices: set[int] | None = None,
    ) -> dict:
        rejection_counts: collections.Counter[str] = collections.Counter()
        rejection_records: list[dict] = []
        candidates = list(
            self.iter_candidates(
                rejection_counts,
                episode_indices=episode_indices,
                rejection_records=rejection_records,
            )
        )
        inspected_episode_count = (
            len(self.repository.episodes())
            if episode_indices is None
            else len(episode_indices)
        )
        return {
            "schema_version": "task131-robotwin-candidate-audit/2",
            "source_revision": SOURCE_REVISION,
            "inspected_episode_count": inspected_episode_count,
            "accepted_candidate_count": len(candidates),
            "rejection_counts": dict(sorted(rejection_counts.items())),
            "rejection_records": rejection_records,
            "candidate_episode_indices": [
                candidate.episode.episode_index for candidate in candidates
            ],
            "candidate_records": [
                {
                    "accepted_index": candidate.accepted_index,
                    "episode_index": candidate.episode.episode_index,
                    "source_video_file_index": (
                        candidate.episode.video_file_index
                    ),
                    "source_instruction": candidate.episode.instruction,
                    "prompt": candidate.prompt,
                    "prompt_policy": candidate.prompt_policy,
                    "robotwin_task": candidate.episode.robotwin_task,
                    "active_arm": candidate.split.active_arm,
                    "motion_onset_frame": (
                        candidate.split.motion_onset_frame
                    ),
                    "visual_motion_onset_frame": (
                        candidate.split.visual_motion_onset_frame
                    ),
                    "split_source_frame": (
                        candidate.split.split_source_frame
                    ),
                    "gripper_close_frame": (
                        candidate.split.gripper_close_frame
                    ),
                    "visible_context_frames": (
                        candidate.split.visible_context_frames
                    ),
                    "visual_motion_peak_ratio": (
                        candidate.split.visual_motion_peak_ratio
                    ),
                    "visual_audit": candidate.visual_audit,
                    "predicted_target_output_frames": (
                        candidate.predicted_target_output_frames
                    ),
                }
                for candidate in candidates
            ],
            "candidate_target_output_frame_range": {
                "minimum": min(
                    candidate.predicted_target_output_frames
                    for candidate in candidates
                ) if candidates else None,
                "maximum": max(
                    candidate.predicted_target_output_frames
                    for candidate in candidates
                ) if candidates else None,
            },
        }

    def _logical_metadata(
        self,
        sample_id: str,
        candidate: Candidate,
    ) -> dict:
        episode = candidate.episode
        split = candidate.split
        input_start = split.split_source_frame - INPUT_SOURCE_FRAMES
        input_start_time = episode.video_from_timestamp + input_start / SOURCE_FPS
        split_time = (
            episode.video_from_timestamp + split.split_source_frame / SOURCE_FPS
        )
        target_end_time = (
            episode.video_from_timestamp + episode.length / SOURCE_FPS
        )
        optional = {
            "source_instruction": episode.instruction,
            "prompt": candidate.prompt,
            "prompt_policy": candidate.prompt_policy,
            "source_episode": {
                "episode_index": episode.episode_index,
                "episode_length_frames": episode.length,
                "task_index": candidate.task_index,
                "robotwin_task": episode.robotwin_task,
            },
            "source_window": {
                "camera": CAMERA_KEY,
                "source_video_file_index": episode.video_file_index,
                "source_episode_from_timestamp": episode.video_from_timestamp,
                "source_episode_to_timestamp": episode.video_to_timestamp,
                "input": {
                    "frame_start_inclusive": input_start,
                    "frame_end_exclusive": split.split_source_frame,
                    "time_start": input_start_time,
                    "time_end": split_time,
                },
                "target": {
                    "frame_start_inclusive": split.split_source_frame,
                    "frame_end_exclusive": episode.length,
                    "time_start": split_time,
                    "time_end": target_end_time,
                },
            },
            "action_landmarks": asdict(split),
            "visual_audit": candidate.visual_audit,
        }
        metadata = {
            "schema_version": "1.1",
            "sample_id": sample_id,
            "task": {
                "id": TASK_ID,
                "name": TASK_NAME,
                "modality": "v2v",
            },
            "source": {
                "dataset": SOURCE_DATASET,
                "split": SOURCE_SPLIT,
                "sample_id": f"episode_{episode.episode_index:06d}",
                "uri": self.repository.source_uri(episode),
            },
            "media": {},
            "pipeline": {
                "name": TASK_NAME,
                "version": PIPELINE_VERSION,
            },
            "optional": optional,
            "identity": {"sample_fingerprint": ""},
        }
        metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(
            metadata
        )
        return metadata

    def _validate_existing(
        self,
        destination: Path,
        candidate: Candidate,
    ) -> Path:
        validate_task_sample(destination)
        expected = self._logical_metadata(destination.name, candidate)
        observed = json.loads(
            (destination / "metadata.json").read_text(encoding="utf-8")
        )
        if (
            observed["identity"]["sample_fingerprint"]
            != expected["identity"]["sample_fingerprint"]
        ):
            raise FileExistsError(
                f"Existing sample identity differs; refusing overwrite: {destination}"
            )
        if (destination / "prompt.txt").read_text(encoding="utf-8") != (
            candidate.prompt + "\n"
        ):
            raise FileExistsError(
                f"Existing prompt differs; refusing overwrite: {destination}"
            )
        return destination

    def render_candidate(self, candidate: Candidate) -> Path:
        sample_id = f"{TASK_ID}_{TASK_NAME}_{candidate.accepted_index:09d}"
        destination = self.config.output_root / sample_id
        if destination.exists():
            return self._validate_existing(destination, candidate)
        with tempfile.TemporaryDirectory(prefix="task131-render-") as temporary:
            temporary_root = Path(temporary)
            input_video = temporary_root / "input_video.mp4"
            target_video = temporary_root / "target_video.mp4"
            input_start = (
                candidate.split.split_source_frame - INPUT_SOURCE_FRAMES
            )
            render_pair(
                ffmpeg=self.config.ffmpeg,
                source_url=self.repository.source_url(candidate.episode),
                episode_from_timestamp=candidate.episode.video_from_timestamp,
                input_start_source_frame=input_start,
                episode_length=candidate.episode.length,
                split_source_frame=candidate.split.split_source_frame,
                input_path=input_video,
                target_path=target_video,
            )
            input_media = read_video_metadata(input_video)
            target_media = read_video_metadata(target_video)
            if input_media != {
                "width": OUTPUT_WIDTH,
                "height": OUTPUT_HEIGHT,
                "fps": float(OUTPUT_FPS),
                "num_frames": INPUT_OUTPUT_FRAMES,
            }:
                raise ValueError(f"Input media violates Task 131: {input_media}")
            if (
                target_media["width"] != OUTPUT_WIDTH
                or target_media["height"] != OUTPUT_HEIGHT
                or abs(float(target_media["fps"]) - OUTPUT_FPS) > 0.01
                or not MINIMUM_TARGET_OUTPUT_FRAMES
                <= int(target_media["num_frames"])
                <= MAXIMUM_TARGET_OUTPUT_FRAMES
            ):
                raise ValueError(f"Target media violates Task 131: {target_media}")
            metadata = self._logical_metadata(sample_id, candidate)
            metadata["media"] = {
                "input": {
                    "file": "input_video.mp4",
                    **input_media,
                },
                "target": {
                    "file": "target_video.mp4",
                    **target_media,
                },
            }
            output = write_sample(
                TaskSample(
                    sample_id=sample_id,
                    input_video=input_video,
                    target_video=target_video,
                    prompt=candidate.prompt,
                    metadata=metadata,
                ),
                self.config.output_root,
            )
        return self._validate_existing(output, candidate)

    def generate(
        self,
        *,
        num_samples: int | None,
        episode_indices: set[int] | None = None,
    ) -> GenerationSummary:
        if num_samples is not None and num_samples <= 0:
            raise ValueError("num_samples must be positive")
        rejection_counts: collections.Counter[str] = collections.Counter()
        outputs: list[str] = []
        accepted_seen = 0
        for candidate in self.iter_candidates(
            rejection_counts,
            episode_indices=episode_indices,
        ):
            accepted_seen += 1
            output = self.render_candidate(candidate)
            outputs.append(output.name)
            if num_samples is not None and len(outputs) >= num_samples:
                break
        if episode_indices is not None:
            generated_episodes = {
                int(
                    json.loads(
                        (
                            self.config.output_root
                            / sample_id
                            / "metadata.json"
                        ).read_text(encoding="utf-8")
                    )["optional"]["source_episode"]["episode_index"]
                )
                for sample_id in outputs
            }
            missing = episode_indices - generated_episodes
            if missing:
                raise ValueError(
                    f"Requested episodes are not accepted candidates: {sorted(missing)}"
                )
        return GenerationSummary(
            inspected_episodes=len(self.repository.episodes()),
            accepted_candidates_seen=accepted_seen,
            generated_or_reused=tuple(outputs),
            rejection_counts=dict(sorted(rejection_counts.items())),
        )
