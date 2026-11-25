"""Frozen Task_146 configuration."""

TASK_ID = "Task_146"
TASK_NAME = "video_action_boundary_visualization"
PIPELINE_NAME = "task146-perception-test-action-timeline"
PIPELINE_VERSION = "2.1.2"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_146_video_action_boundary_visualization_data-pipeline/"
)
VIDEOS_URI = RAW_PREFIX + "archives/train_videos.zip"
ANNOTATIONS_URI = RAW_PREFIX + "annotations/action_localisation_train_annotations.zip"
MANIFEST_URI = RAW_PREFIX + "audit/selected_1000_manifest.json"
PROMPT_INSTRUCTION = (
    "Overlay a frame-aligned action timeline on the complete video. Use the exact action-to-RGB "
    "mapping below: fill an interval with its action color only while that action is active, "
    "render every inactive interval neutral gray, and draw no words in the target video."
)
PALETTE_RGB = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200),
    (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
    (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
]
