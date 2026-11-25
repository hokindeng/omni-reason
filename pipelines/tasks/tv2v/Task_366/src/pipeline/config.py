"""Frozen Task 366 constants."""

TASK_ID = "Task_366"
TASK_NAME = "frame_aligned_bimanual_hand_skeleton_overlay"
PIPELINE_VERSION = "0.2.0"
DATASET_NAME = "InterHand2.6M-30fps-v1.0"
DEFAULT_BUCKET = "__OMNI_TV2V_BUCKET__"
DEFAULT_ROOT_PREFIX = (
    "raw/2026-08-28_tv2v-rv2v-candidates/"
    "08_InterHand2.6M-30fps/extracted"
)
CANONICAL_RAW_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/2026-08-28_tv2v-rv2v-candidates/"
    "08_InterHand2.6M-30fps/"
)
CANONICAL_FINAL_URI = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_366_frame_aligned_bimanual_hand_skeleton_overlay/"
)
VALIDATION_URI_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/validation/"
    "Task_366_frame_aligned_bimanual_hand_skeleton_overlay/runs/"
)
PROMPT = (
    "Overlay the visible left- and right-hand finger skeletons on this video. "
    "Preserve the original camera view, motion, timing, and all other visible content."
)
FPS = 30
RENDERER_REVISION = "interhand-overlay-v1"
RIGHT_COLOR = (255, 91, 61, 238)
LEFT_COLOR = (39, 215, 255, 238)
ROOT_JOINTS = {"right": 20, "left": 41}
HAND_RANGES = {"right": range(0, 21), "left": range(21, 42)}
MIN_FRAMES = 20
STRUCTURAL_CANDIDATE_COUNT = 84_182
