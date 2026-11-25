TASK_ID = "Task_424"
TASK_NAME = "dynamic_snow_video_removal"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"

PROMPT = (
    "Remove the synthetic snow and haze from this video and restore the corresponding clear "
    "scene. Preserve scene content, object and camera motion, framing, frame order, and timing."
)

DATASET_NAME = "Realistic Video DeSnowing Dataset (RVSD)"
UPSTREAM_PROJECT = "https://haoyuchen.com/VideoDesnowing"
UPSTREAM_REPOSITORY = "https://github.com/haoyuc/VideoDesnowing"
UPSTREAM_COMMIT = "f53a69cb080b625aaf8e03866d9f6e18b309c13c"
UPSTREAM_TRAIN_ARCHIVE = "train.zip"
UPSTREAM_TRAIN_FILE_ID = "1v7LQvCMdQOrT1dc7QcrwiYPL5t069nT2"
UPSTREAM_TRAIN_BYTES = 6_968_719_898
UPSTREAM_TRAIN_SHA256 = (
    "67c34d974ede71210e820e8512376859d3933911ecf9c2ee545258531ea2df7c"
)
RAW_TRAIN_VERSION_ID = "P_N.Fs6vRp664NTIlov0ffUs736OfFvJ"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_424_dynamic_snow_video_removal_data-pipeline"
)
FINAL_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_424_dynamic_snow_video_removal/"
)

# Ordered JPEG sequences have no publisher-declared capture cadence. This is a presentation rate,
# not a claim about native camera FPS. Frames are never resampled.
PRESENTATION_FPS = 30
ENCODE_CRF = 18
ENCODE_PRESET = "medium"
