"""Frozen Task 355 task and renderer constants."""

TASK_ID = "Task_355"
TASK_NAME = "reference_guided_isolated_sign_word_caption_overlay"
MODALITY = "v2v"
PIPELINE_NAME = "task355-popsign-word-caption-overlay"
PIPELINE_VERSION = "0.2.0"

DATASET = "Georgia Tech PopSign ASL v1.0"
DATASET_ROOT = "https://signdata.cc.gatech.edu"
GAME_INDEX_URL = f"{DATASET_ROOT}/view/datasets/popsign_v1_0/game/index.html"
LABEL_COUNT = 50
CLIPS_PER_LABEL = 60
MAX_CLIPS_PER_PARTICIPANT_PER_LABEL = 10
EXPECTED_FULL_UNITS = LABEL_COUNT * CLIPS_PER_LABEL
DISPLAY_LABEL_OVERRIDES = {"glasswindow": "GLASS / WINDOW"}

CARD_HEIGHT_FRACTION = 0.20
CARD_MIN_HEIGHT = 64
CARD_HORIZONTAL_PADDING_FRACTION = 0.06
CARD_BACKGROUND_RGBA = (0, 0, 0, 190)
CARD_TEXT_RGBA = (255, 255, 255, 255)
CARD_STROKE_RGBA = (0, 0, 0, 255)
CARD_STROKE_WIDTH = 2


def build_prompt(display_label: str) -> str:
    if not display_label or display_label != display_label.upper():
        raise ValueError("display label must be non-empty uppercase text")
    return (
        "Preserve the complete Input video, including its timing, framing, and scene. "
        f"Overlay the exact English caption {display_label!r} as a readable bottom caption "
        "throughout the video. Do not add, remove, or alter "
        "anything outside that caption overlay."
    )
