TASK_ID = "Task_163"
TASK_NAME = "temporal_video_alpha_matting"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.1"
WINDOW_FRAMES = 32
PROMPT = (
    "Extract a temporally stable grayscale alpha matte for the foreground subject in every frame, "
    "preserving the source frame order, timing, geometry, and fine boundary details."
)
RAW_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_163_temporal_video_alpha_matting/"
    "archives/VideoMatte240K.tar"
)
RAW_SHA256 = "c970c29bbf81bc877020f9eb7d97fa80b05a1f26a1037dfd6690f750c1f59406"
