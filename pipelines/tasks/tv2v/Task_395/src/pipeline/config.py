from __future__ import annotations
TASK_ID="Task_395"
TASK_NAME="robust_moving_foreground_segmentation"
TASK_DIR=f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_NAME="task395-annotation-overlay"
PIPELINE_VERSION="1.2.2"
MIN_PERSISTENT_COMPONENT_PIXELS=9
MIN_PERSISTENT_COMPONENT_SHARE=0.15
MIN_LOCAL_STATIC_FRACTION=0.60
SCHEMA_VERSION="1.2"
MAX_FRAMES=81
MIN_FRAMES=24
IMAGE_SEQUENCE_FPS=10.0
MIN_PLAYBACK_FPS=5.0
ALPHA=0.45
GREEN_RGB=[0,255,0]
PROMPT=("Identify every genuine foreground object that moves at any point in the input video. "
        "Once an object has moved, keep it covered by a semi-transparent green mask even if it later stops. "
        "Do not mask objects that remain stationary throughout the entire input video. Ignore cast shadows, "
        "lighting changes, waving vegetation, water, weather, dynamic background, sensor noise, and camera jitter. Preserve all "
        "other visible pixels and the declared playback timing. Black padding marks pixels outside the "
        "source dataset's official valid annotation region; leave that padding unchanged.")
RAW_PREFIX="s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_395_robust_moving_foreground_segmentation_data-pipeline/"
