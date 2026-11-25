"""Frozen Task_289 configuration."""

TASK_ID = "Task_289"
TASK_NAME = "assembly_mistake_detection_annotation"
PIPELINE_NAME = "task289-assembly101-mistake-status"
PIPELINE_VERSION = "2.0.0"
AWS_OWNER_TAGGING = "Owner=task-owner"

HF_REPOSITORY = "cvml-nus/assembly101"
HF_REVISION = "bfc15ea5e3f0bc8f8c232af6c1b45aa137a9d967"
MISTAKE_REPOSITORY = "https://github.com/assembly-101/assembly101-mistake-detection.git"
MISTAKE_COMMIT = "6f3a953267ffb86cdeabf6751af05a75a011a4f8"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_289_assembly_mistake_detection_annotation_data-pipeline/"
)
RAW_CLIP_PREFIX = RAW_PREFIX + "assembly_clips_v2/"
MANIFEST_URI = RAW_PREFIX + "manifests/selected_manifest_v3.json"

# One v1 clip carried an MP4 duration equal to its final packet PTS. The final
# packet was therefore hidden by independent FFmpeg/OpenCV decode even though
# nb_frames declared it. Keep v1 immutable and route only the repaired,
# losslessly equivalent source to a versioned Raw URI.
RAW_CLIP_REPAIRS = {
    "nusar-2021_action_both_9024-c13b_9024_user_id_2021-02-23_150503::e2": {
        "source_uri": (
            RAW_PREFIX
            + "assembly_clips_v1/"
            + "nusar-2021_action_both_9024-c13b_9024_user_id_2021-02-23_150503/"
            + "HMC_84347414_mono10bit.mp4"
        ),
        "source_sha256": "dd9ec2358221f8a8fbdde79cc45ce20a3973e18b8f75087e0a9ca75053f211d4",
        "source_version_id": "B9uKEWy7ZXoy4gtEEfJPfpEcET_MQ_XF",
        "target_uri": (
            RAW_PREFIX
            + "assembly_clips_v1_repairs/container_duration_v1/"
            + "nusar-2021_action_both_9024-c13b_9024_user_id_2021-02-23_150503/"
            + "HMC_84347414_mono10bit.mp4"
        ),
        "method": "lossless-remux-container-duration",
    }
}
# v1 repairs remain immutable provenance. The corrected assembly-boundary clips all use
# the new v2 prefix and therefore have no URI overrides.
RAW_CLIP_URI_OVERRIDES: dict[str, str] = {}

STATIC_VIEW_INDEX = 3
STATIC_CAMERA_FILE = "C10118_rgb.mp4"
EGO_VIEW_BY_CAMERA = {
    "HMC_84346135_mono10bit.mp4": 1,
    "HMC_21176875_mono10bit.mp4": 1,
    "HMC_84347414_mono10bit.mp4": 2,
    "HMC_21176623_mono10bit.mp4": 2,
    "HMC_84355350_mono10bit.mp4": 3,
    "HMC_21110305_mono10bit.mp4": 3,
    "HMC_84358933_mono10bit.mp4": 4,
    "HMC_21179183_mono10bit.mp4": 4,
}

ANNOTATION_FPS = 30
SOURCE_VIDEO_FPS = 60
# Raw-intake utilities predate the sampled output contract and use this name
# exclusively for the immutable 60 FPS source clips.
VIDEO_FPS = SOURCE_VIDEO_FPS
OUTPUT_VIDEO_FPS = 10
OUTPUT_NUM_FRAMES = 81
SOURCE_FRAME_STEP = SOURCE_VIDEO_FPS // OUTPUT_VIDEO_FPS
SOURCE_WINDOW_FRAMES = OUTPUT_NUM_FRAMES * SOURCE_FRAME_STEP

# A semantic core is a complete, non-overlapping partition of one assembly
# process. Every core is expanded inside the same source clip to one exact
# 486-frame source window and then sampled every sixth frame. Keeping cores at
# most 426 frames reserves at least 30 source frames (0.5 seconds) of context
# on both sides of every internal core, all inside the 81-frame model budget.
SEMANTIC_CORE_TARGET_FRAMES = 360
SEMANTIC_CORE_MIN_FRAMES = 180
SEMANTIC_CORE_MAX_FRAMES = 426
SEMANTIC_NEUTRAL_MIN_FRAMES = 30
SEMANTIC_BOUNDARY_CONTEXT_FRAMES = 30
EXPECTED_SEMANTIC_CANDIDATES = 29_134
INPUT_CRF = 12
TARGET_CRF = 4
ENCODER_PRESET = "veryfast"

PROMPT = (
    "Watch this assembly segment and judge every visible action using the preceding context in "
    "the clip. Overlay a compact status bar at the top, away from the assembly workspace, "
    "showing the current action label, marked OK in green when the action is correct, or "
    "MISTAKE in red with the error type when the action is wrong. Show a dash when no action is "
    "being performed, update the bar when the action state changes, "
    "and keep everything else in the video unchanged."
)

# RGB colors; Pillow draws them directly and OpenCV decodes them as BGR during audit.
BAR_BACKGROUND_RGB = (20, 24, 30)
BAR_NEUTRAL_RGB = (105, 113, 124)
BAR_OK_RGB = (28, 170, 86)
BAR_MISTAKE_RGB = (218, 54, 51)
BAR_TEXT_RGB = (245, 247, 250)

NORMALIZED_MISTAKE_REMARK = {
    "wrong order": "wrong order",
    "worng order": "wrong order",
    "wrong position": "wrong position",
    "shouldn't have happened": "shouldn't have happened",
    "shouln't have happened": "shouldn't have happened",
    "previous is a mistake": "previous one is mistake",
    "previous one is a mistake": "previous one is mistake",
    "previous one is mistake": "previous one is mistake",
    "previous one was mistake": "previous one is mistake",
}
