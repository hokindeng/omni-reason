"""Frozen Task_320 identities and namespaces."""

TASK_ID = "Task_320"
TASK_NAME = "urdf_conditioned_egocentric_human_to_robot_video_editing"
TASK_MODALITY = "rv2v"
SOURCE_REVISION = "7371e5fbaff39a78f74df253af790f737657fedd"
REFERENCE_RENDER_REVISION = "644557940e0bca000460da3a7bded1b93fb1e4a1"

RAW_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_320_urdf_conditioned_egocentric_human_to_robot_video_editing_data-pipeline/"
)
RAW_KEY_PREFIX = (
    "raw/taxonomy/"
    "Task_320_urdf_conditioned_egocentric_human_to_robot_video_editing_data-pipeline/"
)
HISTORICAL_V3_POOL_KEY_PREFIX = f"{RAW_KEY_PREFIX}accepted/v3/pool/"
ACCEPTED_POOL_KEY_PREFIX = f"{RAW_KEY_PREFIX}accepted/v3.1/core/"
ACCEPTED_KEY_PREFIX = ACCEPTED_POOL_KEY_PREFIX
RESELECTED_POOL_KEY_PREFIX = f"{RAW_KEY_PREFIX}accepted/v3.2/core/"
FINAL_POOL_KEY_PREFIXES = (
    ACCEPTED_POOL_KEY_PREFIX,
    RESELECTED_POOL_KEY_PREFIX,
)
RAW_FINAL_CONTROL_KEY_PREFIX = (
    f"{RAW_KEY_PREFIX}_control/2026-08-29/"
    "clip-pool-v32-reference-complete-reselection-r1/final/"
)
POPULATION_KEY = f"{RAW_FINAL_CONTROL_KEY_PREFIX}final-population.json"
POPULATION_VERSION_ID = "lrd6TYrkrtEdYGqZyzPXwYuzMikwiOAv"
POPULATION_SHA256 = "d289ecf95b10079c49a84b98e58c0ef9e9fe94c92612366fbb90eeff454b16e4"
RAW_READBACK_KEY = f"{RAW_FINAL_CONTROL_KEY_PREFIX}readback.json"
RAW_READBACK_VERSION_ID = "nDkYFnPTsQf1sjIFHlbkotwZtrA95VSf"
RAW_READBACK_SHA256 = "9345344863b1a5cf205403a01ae6c417ec79b352597b842df861a19dea566622"
RAW_SEAL_KEY = f"{RAW_FINAL_CONTROL_KEY_PREFIX}seal.json"
RAW_SEAL_VERSION_ID = "n0ThMbR6.iL9c3LeLu2SO1owlTyDw.A9"
RAW_SEAL_SHA256 = "a9045b128297d02ff93b840aae73fff09000a059b463a0017293b36f3b781076"
SELECTED_OBJECT_INVENTORY_SHA256 = (
    "66bf7700ea342af3648d7b0bad4dc428f7b62f4d4cd0b50431c4d7c81323fc0f"
)
EXPECTED_FULL_SAMPLES = 10_000
SELECTED_LONG_SAMPLES = 7_574
SELECTED_SHORT_SAMPLES = 2_426
VALIDATION_ROOT = (
    "s3://__OMNI_RV2V_BUCKET__/validation/"
    "Task_320_urdf_conditioned_egocentric_human_to_robot_video_editing/"
)
FINAL_URI = (
    "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
    "Task_320_urdf_conditioned_egocentric_human_to_robot_video_editing/"
)

MAX_DURATION_SECONDS = 10.0
SHORT_DURATION_SECONDS = 1.0
MAX_SHORT_FRACTION = 0.25
MIN_OUTPUT_FPS = 15
SCOPES = ("hand-only", "hand-arm")


def canonical_sample_id(ordinal: int) -> str:
    """Return the repository-required deterministic nine-digit sample ID."""
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
        raise ValueError("ordinal must be a non-negative integer")
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
