"""Frozen task-wide definition constants for Task 300."""

from __future__ import annotations

from collections.abc import Iterable

TASK_ID = "Task_300"
TASK_NAME = "visor_egocentric_entity_mask_and_label_overlay"
MODALITY = "rv2v"
PIPELINE_NAME = "task300-visor-entity-mask-label-overlay"
PIPELINE_VERSION = "1.0.0"
REFERENCE_PATH = "reference/entity_palette.json"
REFERENCE_SCHEMA = "task300-entity-palette/1"


def _entity_sort_key(name: str) -> tuple[int, str, str]:
    lower = name.casefold()
    is_hand_or_glove = "hand" in lower or "glove" in lower
    return (0 if is_hand_or_glove else 1, lower, name)


def ordered_entity_names(names: Iterable[str]) -> list[str]:
    """Return the unique, human-readable entity names in frozen Prompt order."""

    unique: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name or name != " ".join(name.split()):
            raise ValueError(f"invalid entity name for Prompt: {name!r}")
        unique.add(name)
    if not unique:
        raise ValueError("Task 300 Prompt requires at least one rendered entity name")
    return sorted(unique, key=_entity_sort_key)


def build_prompt() -> str:
    """Build the exact Reference-conditioned task instruction."""

    return (
        "Using reference/entity_palette.json, add a semi-transparent mask and a readable "
        "label to every referenced tracked object wherever it appears in this clip. Apply "
        "each object's exact RGB value to its mask and use its label as the visible text. "
        "Use leader lines when needed to connect labels to masks. Preserve the original "
        "timing, geometry, camera motion, and all unreferenced pixels."
    )

SOURCE_INVENTORY_SCHEMA = "task157-visor-source-inventory/1"
SOURCE_INVENTORY_SHA256 = (
    "315a29e50bd738a5687d2d8390295988df9008d1a18ec454dae7d338e599687f"
)
CANDIDATE_MANIFEST_SCHEMA = "task300-visor-candidate-manifest/1"
ALLOWED_SPLITS = ("train", "val")
FRAME_WIDTH = 854
FRAME_HEIGHT = 480
MASK_ALPHA_NUMERATOR = 115
MASK_ALPHA_DENOMINATOR = 255
LABEL_FONT_SIZE = 18
LABEL_HORIZONTAL_PADDING = 5
LABEL_VERTICAL_PADDING = 3
LABEL_MARGIN = 2
LABEL_LEADER_WIDTH = 2
ENCODER_CODEC = "libx264"
ENCODER_PIXEL_FORMAT = "yuv420p"
ENCODER_QUANTIZER = 0
ENCODER_PRESET = "medium"
CODEC_SUPPORT_DILATION_PIXELS = 3


def nominal_fps(video_id: str) -> int:
    """Return the EPIC nominal FPS used by the admitted VISOR release."""

    suffix = video_id.rsplit("_", 1)[-1]
    if not suffix.isdigit() or len(suffix) not in {2, 3}:
        raise ValueError(f"invalid EPIC video ID: {video_id}")
    return 60 if len(suffix) == 2 else 50
