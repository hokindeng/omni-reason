import hashlib
import re
from pathlib import Path

TASK_ID = "Task_34"
TASK_NAME = "motion_transfer"
DATASET_NAME = "Penn Action"
RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_34_motion_transfer_data-pipeline/penn_action"
FINAL_S3_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_34_motion_transfer"
ARCHIVE_KEY = "raw/taxonomy/Task_34_motion_transfer_data-pipeline/penn_action/Penn_Action.tar.gz"
OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/gate-b/Task_34_motion_transfer")
WINDOW_SIZE = 64
STRIDE = 32
EXPECTED_SOURCE_SEQUENCE_COUNT = 2326
BBOX_TAIL_REPAIR_SEQUENCE_IDS = ("1154", "1865")
RAW_WINDOW_CANDIDATE_COUNT = 4117
EXPECTED_SAMPLE_COUNT = 3386
EXTRA_WINDOW_COUNT = EXPECTED_SAMPLE_COUNT - EXPECTED_SOURCE_SEQUENCE_COUNT
WINDOW_SELECTION_SALT = "task34-penn-window-selection-v1"
FPS = 30
WIDTH = 640
HEIGHT = 480
PIPELINE_VERSION = "9.0.0-penn-bbox-rtmpose-first-window64-stride32"
PUBLISHER_RENDERER_SHA256 = "1fbd4c8e1d868f8483c33cab26479f68f3b32cb70b73325aa75498883f86e121"
MEDIAPIPE_VERSION = "0.10.21"
OPENCV_HEADLESS_VERSION = "4.11.0.86"
POSE_DETECTION_MODEL_SHA256 = "9ba9dd3d42efaaba86b4ff0122b06f29c4122e756b329d89dca1e297fd8f866c"
POSE_LANDMARK_MODEL_SHA256 = "e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f"
RTMLIB_VERSION = "0.0.16"
ONNXRUNTIME_VERSION = "1.28.0"
RTMPOSE_MODEL_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip"
)
RTMPOSE_MODEL_SHA256 = "df0c0fa91e9870b1515dcaff741fd76cc753dcfb12786862f61b243bae81cd52"
RTMPOSE_INPUT_SIZE = (288, 384)
RTMPOSE_BBOX_EXPANSION = 0.15
RTMPOSE_MIN_JOINT_CONFIDENCE = 0.12
RTMPOSE_ORIENTATION_ORDER = (0, 90, 270, 180)
RTMPOSE_LANDSCAPE_ROTATION_RATIO = 1.35
RTMPOSE_CUT_MEAN_ABSDIFF_THRESHOLD = 45.0 / 255.0
RTMPOSE_CUT_ANALYSIS_SIZE = (160, 120)
POSE_LANDMARK_CONFIDENCE = 0.20
POSE_MIN_COMMON_ANCHORS = 4
POSE_FRAME_ALIGNMENT_MAX_MEDIAN_DIAG = 0.08
POSE_FRAME_ALIGNMENT_MAX_ANCHOR_DIAG = 0.12
OFFICIAL_SENTINEL_MAX_COORDINATE = 2.0
OFFICIAL_STABLE_MIN_COVERAGE = 0.90
OFFICIAL_STABLE_MIN_CONNECTED_JOINTS = 5
MODEL_STABLE_MIN_CONNECTED_JOINTS = 5
MODEL_RECOVERY_MIN_JOINTS_PER_FRAME = 8
MODEL_STABLE_MIN_ACCEPTED_FRAME_FRACTION = 0.20
OFFICIAL_DONOR_MIN_ANCHORS = 4
OFFICIAL_DONOR_STABLE_MIN_CONNECTED_JOINTS = 4
OFFICIAL_DONOR_MIN_TOPOLOGY_ANCHORS = 2
OFFICIAL_DONOR_MAX_MEDIAN_DIAG = 0.08
OFFICIAL_DONOR_MAX_FRAME_MEDIAN_DIAG = 0.12
OFFICIAL_DONOR_MAX_ANCHOR_P95_DIAG = 0.20
SEQUENCE_EMPTY_INTERVAL_MIN_FRAMES = 12
SHOT_AWARE_SOURCE_IDS = ("0623",)
SHOT_AWARE_EXPECTED_BOUNDARIES = {"0623": (160, 339, 518)}
SHOT_CUT_MEAN_ABSDIFF_THRESHOLD = 0.10
SHOT_CUT_ANALYSIS_WIDTH = 160
SHOT_CUT_ANALYSIS_HEIGHT = 120
SHOT_STABLE_MIN_VISIBLE_COVERAGE = 0.40
SHOT_RELAXED_MIN_VISIBLE_COVERAGE = 0.30
SHOT_STABLE_MIN_CONNECTED_JOINTS = 4
SHOT_ACTIVE_MIN_VISIBLE_FRACTION = 0.0
SHOT_ACTIVE_MIN_VISIBLE_JOINTS = 1
SHOT_ACTIVE_MIN_RUN_FRAMES = 1
SHOT_ACTIVITY_BRIDGE_MAX_FRAMES = 0
PROMPT = (
    "Render the primary person's frame-aligned articulated motion on a neutral background with orange "
    "joints and gray anatomical bones. Preserve source timing and one stable connected body topology; "
    "reinitialize only at real camera cuts, and leave a cut-delimited shot with no supported person empty. "
    "Keep tracking the same person through occlusion. Do not switch people, bridge cuts, draw motion trails, "
    "or connect non-anatomical joints."
)
TARGET_CONTRACT = (
    "deterministic Penn Action RGB window to articulated-motion pseudo-label; each valid official per-frame "
    "bbox constrains primary-person inference, a degenerate bbox deterministically falls back to the whole "
    "paired RGB frame, sealed RTMPose supplies one model-coordinate track from that same RGB window, and "
    "official joints are used only for deterministic identity/topology diagnostics; one fixed orientation and "
    "one connected Penn-ordered joint topology are frozen for each window; low-confidence or missing model "
    "slots are rejected and completed only from the same window track inside camera-cut boundaries; a "
    "cut-delimited shot with no valid primary-person bbox is empty as a whole, while a single-shot source is "
    "still required to produce one same-window track; no "
    "official coordinate is drawn, no cross-video donor is used, and no coordinate source changes frame to "
    "frame; a strongly landscape primary-person bbox limits fixed-orientation probing to 90/270 degrees so a "
    "horizontal actor cannot be replaced by an upright bystander; gray lines follow fixed Penn anatomy, every "
    "orange point is incident to a gray bone, and Input and "
    "Target preserve the same source-frame order, frame count, 30 fps presentation convention, and affine "
    "letterbox transform; the full candidate set is the deterministic 3,386-window selection from Penn Action "
    "using maximum 64-frame windows, nominal stride 32, native short clips, end-aligned tail coverage, one "
    "required window per source sequence, and fixed SHA-ranked additional windows"
)
RENDERER_CONTRACT_SHA256 = hashlib.sha256(TARGET_CONTRACT.encode("utf-8")).hexdigest()
VALIDATION_ROOT = f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}"


def validation_s3_uri(generation_run_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", generation_run_id):
        raise ValueError("generation run ID must be a 64-character lowercase SHA-256")
    return f"{VALIDATION_ROOT}/runs/{generation_run_id}/gate-b"
