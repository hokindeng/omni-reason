"""Frozen Gate A constants for Task 157.

Formal generation must hash this file (together with the producing commit) and bind
the digest and ``DERIVATION_RULE_VERSION`` into its Generation Run Manifest.
"""

TASK_ID = "Task_157"
TASK_NAME = "hand_object_interaction_segmentation"
MODALITY = "v2v"
PIPELINE_NAME = "task157-visor-stable-anchor-hoi-segmentation"
PIPELINE_VERSION = "2.0.0"

PROMPT_TEXT = (
    "Identify the hands and the object entities associated with their ongoing interactions "
    "throughout the video. In every frame, overlay a semi-transparent blue mask on the left "
    "hand, a green mask on the right hand, and a red mask on all visible regions of each object "
    "entity associated with those hand interactions. Keep everything else in the video unchanged."
)

CONTACT_LABEL_PROVENANCE = "derived (sparse-anchor propagation + mask adjacency)"
CONTACT_MASK_SCOPE = "full referenced VISOR semantic entity"
DERIVATION_RULE_VERSION = "visor-stable-anchor-semantic-entity-v2"

ANNOTATION_RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_157_hand_object_interaction_segmentation_data-pipeline/VISOR/"
)
REUSED_VIDEO_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_18_cooking_next/"
    "EPIC-KITCHENS-100/"
)
CORRECTION_EXCLUDED_VIDEO_IDS = frozenset({"P02_01", "P03_14"})

FRAME_WIDTH = 854
FRAME_HEIGHT = 480
DILATION_ITERATIONS = 5

LEFT_RGB = (0, 0, 255)
RIGHT_RGB = (0, 255, 0)
OBJECT_RGB = (255, 0, 0)
MASK_ALPHA_NUMERATOR = 115
MASK_ALPHA_DENOMINATOR = 255
RENDER_ORDER = ("object", "left_hand", "right_hand")
ENCODER_CODEC = "libx264"
ENCODER_PIXEL_FORMAT = "yuv444p"
ENCODER_QUANTIZER = 0
ENCODER_PRESET = "medium"

AUDIT_SAMPLE_SIZE = 200
AUDIT_PASS_RATE = 0.90
AUDIT_SELECTION_SEED = "task157-gate-a-v1"
AUDIT_MIDPOINT_WEIGHT_MULTIPLIER = 3.0

ALLOWED_SPLITS = ("train", "val")
EXCLUDED_SPLITS = ("test",)


def generation_manifest_contract(config_sha256: str) -> dict[str, object]:
    """Return fields that every Task 157 Generation Run Manifest must contain."""

    return {
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "contact_derivation_rule_version": DERIVATION_RULE_VERSION,
        "contact_label_provenance": CONTACT_LABEL_PROVENANCE,
        "contact_mask_scope": CONTACT_MASK_SCOPE,
        "pipeline_config_sha256": config_sha256,
    }
