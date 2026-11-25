"""Frozen Task 293 identity, temporal, conditioning, and media contract."""

from __future__ import annotations

from dataclasses import dataclass


SOURCE_MANIFEST_SCHEMA = "task293-source-manifest/1"
CANDIDATE_INVENTORY_SCHEMA = "task293-candidate-inventory/1"
PROMPT_SCHEMA = "task293-action-conditioned-rollout-prompt/4"
GENERATION_AUDIT_SCHEMA = "task293-generation-audit/1"
# Gate B formal generation is limited to the reviewed, bounded eight-candidate
# frontier.  Full scope remains disabled until Gate B review accepts the task
# semantics and a separate complete eligible-source inventory is frozen.
EXPECTED_FORMAL_SOURCE_MANIFEST_SHA256: str | None = (
    "521584e5bc5a8c51b02d244d1e3f72039759e9d04c7f9a40585ca659b6479ad0"
)
EXPECTED_FORMAL_CANDIDATE_INVENTORY_SHA256: str | None = (
    "42e46040777c6c28d912222d68fa275d42a49443820b3f9905597989b76ab2b7"
)
# Replacement Gate B / Full scope. These values pin the complete eligible
# frontier emitted for the separately reviewed seven-episode source scope.
EXPECTED_FULL_EPISODE_COUNT = 7
EXPECTED_FULL_CANDIDATE_COUNT = 7_984
EXPECTED_FULL_SOURCE_MANIFEST_SHA256 = (
    "d452cfe41fdb97b393516b66a2e99ec4a5f066e5a16908bb1cd326d4f6a65061"
)
EXPECTED_FULL_CANDIDATE_INVENTORY_SHA256 = (
    "0aca934315676ff0952a686d152a89d56eafd02644a5a4a0df5e8130a7635346"
)
ALLOWED_FORMAL_SOURCE_MANIFEST_SHA256S = frozenset(
    {
        EXPECTED_FORMAL_SOURCE_MANIFEST_SHA256,
        EXPECTED_FULL_SOURCE_MANIFEST_SHA256,
    }
)
ALLOWED_FORMAL_CANDIDATE_INVENTORY_SHA256S = frozenset(
    {
        EXPECTED_FORMAL_CANDIDATE_INVENTORY_SHA256,
        EXPECTED_FULL_CANDIDATE_INVENTORY_SHA256,
    }
)
CANONICAL_FILES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_293"
    task_name: str = "action_conditioned_multiview_robot_world_rollout"
    pipeline_version: str = "0.6.0"
    source_dataset: str = "AgiBotWorld-Beta"
    source_repository: str = "agibot-world/AgiBotWorld-Beta"
    source_code_repository: str = "OpenDriveLab/AgiBot-World"
    source_code_revision: str = "98f136ea6b345db1a08451a2f543d67c1789a809"
    source_license: str = "CC BY-NC-SA 4.0"
    rate_hz: int = 30
    input_frames: int = 180
    target_frames: int = 180
    action_frames: int = 180
    state_dim: int = 14
    # AgiBot publishes the frame-aligned 14D joint-position trajectory under
    # /action/joint/position and documents that it equals joint state. It is
    # retained only as source-audit evidence; the publisher action-config text
    # is the non-leaking model-facing action condition.
    action_dim: int = 14
    ordered_views: tuple[str, ...] = ("head", "left_wrist", "right_wrist")
    prompt_schema: str = PROMPT_SCHEMA
    video_codec: str = "libx264"
    video_codec_name: str = "h264"
    video_pixel_format: str = "yuv420p"
    video_color_range: str = "tv"
    video_threads: int = 1
    timestamp_tolerance_ns: int = 2_000_000

    @property
    def input_seconds(self) -> float:
        return self.input_frames / self.rate_hz

    @property
    def target_seconds(self) -> float:
        return self.target_frames / self.rate_hz

    def sample_id(self, index: int) -> str:
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("candidate index must be a non-negative integer")
        return f"{self.task_id}_{self.task_name}_{index:09d}"

    def validate(self) -> None:
        if (self.task_id, self.task_name, self.pipeline_version) != (
            "Task_293",
            "action_conditioned_multiview_robot_world_rollout",
            "0.6.0",
        ):
            raise ValueError("Task 293 identity/version contract changed")
        if self.source_code_revision != ("98f136ea6b345db1a08451a2f543d67c1789a809"):
            raise ValueError("Task 293 upstream code revision is not pinned")
        if self.source_license != "CC BY-NC-SA 4.0":
            raise ValueError("Task 293 source license declaration changed")
        if (
            self.rate_hz,
            self.input_frames,
            self.target_frames,
            self.action_frames,
            self.state_dim,
            self.action_dim,
        ) != (30, 180, 180, 180, 14, 14):
            raise ValueError("Task 293 temporal or conditioning contract changed")
        if self.ordered_views != ("head", "left_wrist", "right_wrist"):
            raise ValueError("Task 293 view order must be head|left|right")
        if self.prompt_schema != PROMPT_SCHEMA:
            raise ValueError("Task 293 Prompt schema changed")
        if (
            self.video_codec,
            self.video_codec_name,
            self.video_pixel_format,
            self.video_color_range,
            self.video_threads,
        ) != ("libx264", "h264", "yuv420p", "tv", 1):
            raise ValueError("Task 293 deterministic media profile changed")
        if self.timestamp_tolerance_ns <= 0:
            raise ValueError("timestamp tolerance must be positive")


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
