from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_744"
TASK_NAME = "echocardiography_sparse_expert_wall_annotation_visualization"
DATASET = "SegRWMA"
PIPELINE_NAME = "task744-segrwma-sparse-wall-annotation"
PIPELINE_VERSION = "1.1.0"
RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_744_echocardiography_sparse_expert_wall_annotation_visualization_data-pipeline/SegRWMA/"
SOURCE_URL = "https://www.kaggle.com/datasets/xiaoweixumedicalai/regional-wall-motion-abnormality-echo"
FPS = 20
PANEL_HEIGHT = 80
CONTEXT_FRAMES = 2


def prompt_for(annotated_frames_one_based: list[int]) -> str:
    frame_list = ", ".join(str(index) for index in annotated_frames_one_based)
    return (
        f"On frames {frame_list} of this echocardiography clip, visualize the expert regional-wall annotation "
        "with a translucent red mask and yellow contour. Preserve every clip frame and its order. "
        "On all frames, show the specified-frame timeline and whether the current frame is specified for annotation. "
        "Do not infer masks on other frames and do not add audio.\n"
    )


@dataclass(frozen=True)
class PipelineConfig:
    source_root: Path
    output_root: Path
    repository_root: Path
    formal: bool = False

    def validate(self) -> None:
        if not self.source_root.is_dir():
            raise FileNotFoundError(f"source root not found: {self.source_root}")
        if self.output_root.exists() and not self.output_root.is_dir():
            raise ValueError("output root is not a directory")
        if not (self.repository_root / ".git").exists():
            raise ValueError("repository root is not a Git checkout")
