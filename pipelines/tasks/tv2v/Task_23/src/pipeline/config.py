from __future__ import annotations

TASK_ID = "Task_23"
TASK_NAME = "video_outpainting"
PIPELINE_NAME = "Task_23_video_outpainting_data-pipeline"
PIPELINE_VERSION = "0.2.7"
DEFAULT_SOURCE_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_70_video_stabilization/"
    "Selfie_Video_Stabilization/CVPR2021_raw_videos_masks/videos/"
)
DEFAULT_CROP = {"name": "balanced_75", "width_ratio": 0.75,
                "height_ratio": 0.75, "x_anchor": 0.5, "y_anchor": 0.5}
