TASK_ID = "Task_491"
TASK_NAME = "visible_object_instance_segmentation_video"
PIPELINE_VERSION = "0.1.1"

FRAME_COUNT = 24
FRAME_SIZE = 256
FPS = 12
TRAIN_SOURCE_COUNT = 9_749
MINIMUM_IDENTITY_PIXELS = 16
MAX_INTERNAL_GAP_FOR_DUPLICATE_ASSET = 1

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_491_visible_object_instance_segmentation_video_data-pipeline/"
    "tfds/movi_e/256x256/1.0.0"
)

PALETTE = (
    (255, 64, 64), (255, 160, 64), (255, 255, 64), (160, 255, 64),
    (64, 255, 64), (64, 255, 160), (64, 255, 255), (64, 160, 255),
    (64, 64, 255), (160, 64, 255), (255, 64, 255), (255, 64, 160),
    (200, 96, 96), (200, 148, 96), (200, 200, 96), (148, 200, 96),
    (96, 200, 96), (96, 200, 148), (96, 200, 200), (96, 148, 200),
    (96, 96, 200), (148, 96, 200), (200, 96, 200), (200, 96, 148),
)

PALETTE_TEXT = ", ".join(
    f"#{index}=RGB({red},{green},{blue})"
    for index, (red, green, blue) in enumerate(PALETTE, start=1)
)

PROMPT = (
    "Convert the complete input video into a frame-aligned visible object instance segmentation "
    "video. Use pure black RGB(0,0,0) for background and assign every visible foreground object "
    "one fixed color from the task palette. Determine stable object order from the first frame in "
    "which each object occupies at least 16 visible pixels; when several objects first qualify in "
    "the same frame, order their visible-mask centroids left to right, then top to bottom. Objects "
    "that never reach 16 visible pixels follow all qualifying objects and use the same ordering at "
    "their first nonzero frame. Use palette colors in this exact order: "
    + PALETTE_TEXT
    + ". Keep each object's assigned color unchanged across all 24 frames, "
    "including after partial or temporary occlusion. Color only pixels where that object is visible; "
    "do not hallucinate hidden extent, outlines, labels, text, RGB scene content, or interpolated "
    "motion. Preserve the input frame order, 256x256 geometry, 12 fps timing, and 24-frame duration."
)
