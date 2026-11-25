from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_535"
TASK_NAME = "laparoscopic_surgical_smoke_removal"
PIPELINE_VERSION = "0.1.0-importing"
PROMPT = (
    "Remove the visible surgical smoke from this laparoscopic video while preserving the same "
    "tissue, instruments, camera motion, framing, colors, textures, frame order, and timing. "
    "Do not invent anatomy, instruments, or surgical events."
)


@dataclass(frozen=True)
class PipelineConfig:
    dataset_root: Path
    output_root: Path | None = None
    max_sequences: int | None = None
    require_terms_record: bool = True

    def validate(self) -> None:
        if not self.dataset_root.exists() or not self.dataset_root.is_dir():
            raise ValueError(f"dataset_root is not a directory: {self.dataset_root}")
        if self.max_sequences is not None and self.max_sequences <= 0:
            raise ValueError("max_sequences must be positive")
