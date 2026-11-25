from __future__ import annotations

from dataclasses import dataclass


PROMPT_INSTRUCTION = (
    "The Input video shows only the latter part of this sentence in sign "
    "language. Use the English sentence above to reconstruct the missing "
    "earlier signing and output the complete signed sentence. Preserve the "
    "same signer, frontal viewpoint, green-screen background, framing, speed, "
    "and motion order, and keep the observed Input suffix unchanged."
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_586"
    task_name: str = "how2sign_asl_sentence_prefix_reconstruction"
    pipeline_version: str = "0.1.2"
    source_dataset: str = "How2Sign"
    prompt_instruction: str = PROMPT_INSTRUCTION
    fps: int = 16
    width: int = 512
    height: int = 512
    minimum_duration_seconds: float = 2.0
    maximum_duration_seconds: float = 20.0
    codec: str = "h264"
    pixel_format: str = "yuv420p"

    def validate(self) -> None:
        if not self.prompt_instruction.strip():
            raise ValueError("prompt instruction must be nonempty")
        if self.fps <= 0 or self.width <= 0 or self.height <= 0:
            raise ValueError("invalid media configuration")
        if self.width % 2 or self.height % 2:
            raise ValueError("yuv420p geometry must be even")
        if not 0 < self.minimum_duration_seconds <= self.maximum_duration_seconds:
            raise ValueError("invalid duration window")


DEFAULT_CONFIG = PipelineConfig()
