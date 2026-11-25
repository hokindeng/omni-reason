"""Task identity and deterministic rendering policy."""

from __future__ import annotations

TASK_ID = "Task_566"
TASK_NAME = "automatic_descriptive_caption_overlay"
MODALITY = "v2v"
PIPELINE_NAME = "task566-panda-descriptive-caption-overlay"
PIPELINE_VERSION = "0.2.0"

DATASET = "Panda-70M captions joined to DAMO-NLP-SG/VideoRefer-700K media"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_566_automatic_descriptive_caption_overlay_data-pipeline/"
)
SOURCE_REVISION = "2a66ec0c10e168492feceb45cc5a08d42550f9e3"
JOIN_SCHEMA = "task566-videorefer-panda-join/1.0.0"
ARCHIVE_SCHEMA = "task566-videorefer-raw-archive/1.0.0"
INVENTORY_SCHEMA = "task566-caption-source-inventory/1"
SCREENING_SCHEMA = "task566-source-text-screening/1"

CHOICE_POLICY = "task566-multiple-choice-caption/1"
OPTION_LABELS = ("A", "B", "C", "D")
PROMPT_OPENING = "Choose the one option that best describes the visible video."
PROMPT_CLOSING = (
    "Add only the exact text of that option to the bottom caption band. Preserve the "
    "complete source video, including its timing, framing, and scene. Do not add, "
    "remove, or alter anything else."
)

FONT_FILE = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def normalize_caption(value: str) -> str:
    """Normalize publisher whitespace without changing wording or punctuation."""

    if not isinstance(value, str):
        raise ValueError("caption must be text")
    normalized = " ".join(value.split())
    if not normalized or any(ord(character) < 32 for character in normalized):
        raise ValueError("caption must be non-empty printable text")
    return normalized


def build_prompt(options: list[str] | tuple[str, ...]) -> str:
    """Build the exact per-sample multiple-choice transformation instruction."""

    normalized = tuple(normalize_caption(option) for option in options)
    if len(normalized) != len(OPTION_LABELS):
        raise ValueError("Prompt requires exactly four caption options")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Prompt caption options must be unique")
    option_lines = [
        f"{label}. {caption}" for label, caption in zip(OPTION_LABELS, normalized)
    ]
    return "\n".join([PROMPT_OPENING, "", *option_lines, "", PROMPT_CLOSING])


def sample_id(ordinal: int) -> str:
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise ValueError("ordinal must be a non-negative integer")
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"


def validate_prompt(
    prompt: str, options: list[str] | tuple[str, ...], correct_caption: str
) -> None:
    normalized_correct = normalize_caption(correct_caption)
    normalized_options = tuple(normalize_caption(option) for option in options)
    if prompt != build_prompt(normalized_options):
        raise ValueError("Prompt differs from the deterministic choice instruction")
    if normalized_options.count(normalized_correct) != 1:
        raise ValueError("Prompt must contain the correct caption exactly once")
    if "panda" in prompt.casefold():
        raise ValueError("Prompt must not expose the source dataset identity")
