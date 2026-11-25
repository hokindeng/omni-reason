from __future__ import annotations

TASK_ID = "Task_196"
TASK_NAME = "video_deinterlacing_artifact_removal"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_VERSION = "1.0.0-gate-b"
RAW_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_196_video_deinterlacing_artifact_removal/archives/X4K1000FPS.zip"
PROMPT = (
    "Remove interlacing artifacts from this video and restore a clean progressive video. "
    "Eliminate combing, alternating-field displacement, and jagged moving edges while preserving "
    "the subject, background, colors, camera motion, event timing, framing, resolution, frame rate, "
    "and frame count; do not stabilize, crop, recolor, retime, add, or remove scene content."
)
FPS = 15.0
FRAME_COUNT = 30
OUTPUT_SIZE = 512
