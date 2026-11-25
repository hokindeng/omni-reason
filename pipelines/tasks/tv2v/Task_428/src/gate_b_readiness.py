"""Task 428 editing readiness checks over externally measured audit records.

This is control-plane preparation, not a renderer or a claim of media PASS.
The cloud auditor must independently measure the supplied frame/media facts.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from scene_prompt_contract import FPS, FRAMES, ScenePlan

TASK_ID = "Task_428"
TASK_NAME = "same_time_background_and_scenery_replacement"
SIDE = 512


def _sha(value: str) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


@dataclass(frozen=True)
class MediaReadback:
    width: int
    height: int
    num_frames: int
    fps_numerator: int
    fps_denominator: int
    duration_seconds: float
    decoded_frame_sha256: tuple[str, ...]
    renderer_width: int
    renderer_height: int
    resampled: bool

    def validate(self) -> None:
        if (self.width, self.height, self.renderer_width, self.renderer_height) != (SIDE,) * 4:
            raise ValueError("Both media sides must come from a native 512x512 render target")
        if self.resampled:
            raise ValueError("Resampling or super-resolution is not permitted")
        if self.num_frames != FRAMES or len(self.decoded_frame_sha256) != FRAMES:
            raise ValueError("Every encoded side must decode to exactly 81 frames")
        if (self.fps_numerator, self.fps_denominator) != (FPS, 1):
            raise ValueError("Playback must be exactly 15 FPS")
        if abs(self.duration_seconds - FRAMES / FPS) > 0.001:
            raise ValueError("Do not stretch a shorter video into a 5.4-second duration")
        if not all(_sha(value) for value in self.decoded_frame_sha256):
            raise ValueError("Complete decoded-frame hashes are required")


@dataclass(frozen=True)
class FrameWitness:
    source_frame_id: int
    target_frame_id: int
    source_state_sha256: str
    target_state_sha256: str
    source_camera_sha256: str
    target_camera_sha256: str
    source_entity_rgba_sha256: str
    target_entity_rgba_sha256: str
    source_reward: float
    target_reward: float
    source_done: bool
    target_done: bool
    unexpected_reset: bool
    visible_entity_pixels: int

    def validate(self, expected_frame: int) -> None:
        if self.source_frame_id != expected_frame or self.target_frame_id != expected_frame:
            raise ValueError("Input and Target must be the same source moment, not continuation")
        for source, target in (
            (self.source_state_sha256, self.target_state_sha256),
            (self.source_camera_sha256, self.target_camera_sha256),
            (self.source_entity_rgba_sha256, self.target_entity_rgba_sha256),
        ):
            if not _sha(source) or source != target:
                raise ValueError("Gameplay, camera or original entity rendering changed")
        if self.source_reward != self.target_reward or self.source_done != self.target_done:
            raise ValueError("Reward or termination timing changed")
        if self.source_done or self.unexpected_reset:
            raise ValueError("Terminal/reset windows are not eligible")
        if type(self.visible_entity_pixels) is not int or self.visible_entity_pixels <= 0:
            raise ValueError("The foreground audit must actually contain visible subjects")


@dataclass(frozen=True)
class CandidateReadiness:
    plan: ScenePlan
    input_media: MediaReadback
    target_media: MediaReadback
    frames: tuple[FrameWitness, ...]
    original_prompt: str
    source_inventory_sha256: str
    scene_annotation_sha256: str
    source_scene_group: str = ""
    source_scene_evidence_sha256: str = ""

    def validate(self) -> None:
        self.plan.validate()
        self.input_media.validate()
        self.target_media.validate()
        if len(self.frames) != FRAMES:
            raise ValueError("A sparse-frame or 24-frame audit cannot validate an 81-frame pair")
        for offset, witness in enumerate(self.frames):
            witness.validate(self.plan.window_start_frame + offset)
        if self.original_prompt != self.plan.prompt():
            raise ValueError("Prompt does not match this sample's exact verified scene plan")
        if not _sha(self.source_inventory_sha256) or not _sha(self.scene_annotation_sha256):
            raise ValueError("Source and scene annotation provenance must be bound")


def watch_for(plan: ScenePlan) -> tuple[str, str, str]:
    """Human-readable checks derived from the same actual replacement record."""
    plan.validate()
    replacements = "; ".join(
        f"{item.target_object} in place of {item.source_object} {item.location}"
        for item in plan.replacements
    )
    return (
        "Play both complete 5.4-second videos together. Confirm that the characters and "
        "interactive objects perform the same actions at the same moments, and that the "
        "camera follows exactly the same movement.",
        f"Confirm the requested changes are visible: {replacements}. Check the new "
        "shapes and materials, not just a different color or lighting.",
        "Confirm the new scenery stays in place throughout all 81 frames, without "
        "flickering, sliding, covering the subjects, restarting, freezing or adding future action.",
    )


def check_split_groups(plans_and_splits: tuple[tuple[ScenePlan, str], ...]) -> None:
    seen: dict[str, str] = {}
    for plan, split in plans_and_splits:
        plan.validate()
        if split not in {"train", "val", "test"}:
            raise ValueError("Unknown dataset split")
        group = plan.split_group()
        if group in seen and seen[group] != split:
            raise ValueError("Windows or background variants of one trajectory cross dataset splits")
        seen[group] = split


@dataclass(frozen=True)
class ReviewSource:
    trajectory_id: str
    decoded_frame_sha256: tuple[str, ...]
    scene_group: str
    scene_evidence_sha256: str


def check_review_sources(sources: tuple[ReviewSource, ...]) -> None:
    """Shared pre-write guard for both review preparation and formal generation."""
    if len(sources) != 8:
        raise ValueError("This registered Gate B calls for eight representative samples")
    inputs = set()
    trajectories = set()
    scenes = set()
    for source in sources:
        # Compare decoded pictures, not filenames, encoded bytes or target IDs.
        # Re-encoding or assigning another background cannot create a new Input.
        input_identity = source.decoded_frame_sha256
        if len(input_identity) != FRAMES or not all(_sha(v) for v in input_identity):
            raise ValueError("Input deduplication requires all 81 decoded picture hashes")
        if input_identity in inputs:
            raise ValueError("Duplicate Input video: a different Target is not a new review scene")
        inputs.add(input_identity)
        if not source.trajectory_id.strip():
            raise ValueError("Missing independent trajectory identity")
        if source.trajectory_id in trajectories:
            raise ValueError("Gate B needs independent source trajectories, not later windows of one trial")
        trajectories.add(source.trajectory_id)
        if not source.scene_group.strip() or not _sha(source.scene_evidence_sha256):
            raise ValueError("Source-scene diversity requires a grounded, source-only grouping audit")
        if source.scene_group in scenes:
            raise ValueError("A different seed with the same source scenery is not scene diversity")
        scenes.add(source.scene_group)
    # Source/game/camera/design risk coverage and visual quality must still be
    # established by the independent census/selection audit and human review.


def check_review_scope(candidates: tuple[CandidateReadiness, ...]) -> None:
    for candidate in candidates:
        candidate.validate()
    check_review_sources(tuple(ReviewSource(
        c.plan.trajectory_id, c.input_media.decoded_frame_sha256,
        c.source_scene_group, c.source_scene_evidence_sha256,
    ) for c in candidates))
