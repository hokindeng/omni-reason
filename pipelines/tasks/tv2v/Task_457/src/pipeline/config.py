"""Frozen task-wide configuration and Prompt construction for Task 457."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

TASK_ID = "Task_457"
TASK_NAME = "clevrer_counterfactual_event_visualization"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_457_clevrer_counterfactual_event_visualization_data-pipeline/"
)
PIPELINE_NAME = "task457-clevrer-counterfactual-event-visualization"
SPLIT_ORDER = {"train": 0, "validation": 1}
GATE_B_REPRESENTATIVE_INDICES = (
    1454,
    1567,
    4204,
    5703,
    5828,
    8079,
    11103,
    13854,
)

PROMPT_PREAMBLE = (
    "Watch the complete synthetic-physics video and answer the official "
    "counterfactual question. For every listed candidate event, determine "
    "whether it would happen if the object specified in the question were "
    "removed. Each candidate event below has a one-based Event number. Produce "
    "the same complete video with a compact static bottom panel containing one "
    "large numbered square for each Event. Color a square green when that Event "
    "happens in the official what-if outcome and red when it does not happen. "
    "Put only the number inside each square; do not add status words. Treat the "
    "colors as final official what-if outcomes, not observed-video timestamps. "
    "Do not change the underlying scene, animate the colors, or invent event times."
)


def _clean_text(value: str, *, field: str) -> str:
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"{field} must be non-empty")
    return cleaned


def build_prompt(question: str, choices: Sequence[str]) -> str:
    """Build model-visible Prompt bytes without answer labels or programs."""
    question_text = _clean_text(question, field="question")
    choice_texts = [
        _clean_text(value, field=f"choice {index}")
        for index, value in enumerate(choices)
    ]
    if not choice_texts:
        raise ValueError("counterfactual question must have at least one choice")
    lines = [PROMPT_PREAMBLE, "", f"Question: {question_text}", "Candidate events:"]
    lines.extend(
        f"Event {event_number}: {value}"
        for event_number, value in enumerate(choice_texts, start=1)
    )
    prompt = "\n".join(lines)
    if prompt.endswith("\n"):
        raise AssertionError("Prompt must not end with a newline")
    return prompt


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = TASK_ID
    task_name: str = TASK_NAME
    modality: str = "v2v"
    pipeline_name: str = PIPELINE_NAME
    pipeline_version: str = "1.3.0"
    raw_prefix: str = RAW_PREFIX
    output_codec: str = "libx264"
    output_pixel_format: str = "yuv420p"
    output_crf: int = 18
    output_preset: str = "medium"
    output_threads: int = 1
    bottom_outcome_panel_pixels: int = 64
    overlay_alpha: int = 218
    outcome_tile_pixels: int = 44
    outcome_tile_gap_pixels: int = 14
    outcome_tile_number_font_pixels: int = 28
    outcome_happens_rgb: tuple[int, int, int] = (43, 176, 105)
    outcome_not_happens_rgb: tuple[int, int, int] = (221, 70, 70)
    maximum_visible_choices: int = 4
    maximum_questions_per_scene: int = 1

    def validate(self) -> None:
        if (self.task_id, self.task_name, self.modality) != (
            TASK_ID,
            TASK_NAME,
            "v2v",
        ):
            raise ValueError("Task 457 identity is frozen")
        if self.pipeline_name != PIPELINE_NAME or self.pipeline_version != "1.3.0":
            raise ValueError("Task 457 pipeline identity is frozen")
        if self.raw_prefix != RAW_PREFIX:
            raise ValueError("Task 457 Raw prefix is frozen")
        if (
            self.output_codec,
            self.output_pixel_format,
            self.output_crf,
            self.output_preset,
            self.output_threads,
        ) != ("libx264", "yuv420p", 18, "medium", 1):
            raise ValueError("Task 457 output encoding is frozen")
        if (
            self.bottom_outcome_panel_pixels,
            self.overlay_alpha,
            self.outcome_tile_pixels,
            self.outcome_tile_gap_pixels,
            self.outcome_tile_number_font_pixels,
            self.outcome_happens_rgb,
            self.outcome_not_happens_rgb,
            self.maximum_visible_choices,
            self.maximum_questions_per_scene,
        ) != (
            64,
            218,
            44,
            14,
            28,
            (43, 176, 105),
            (221, 70, 70),
            4,
            1,
        ):
            raise ValueError("Task 457 overlay and grouping policy is frozen")

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
