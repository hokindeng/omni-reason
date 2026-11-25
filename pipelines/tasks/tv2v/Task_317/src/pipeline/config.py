TASK_ID = "Task_317"
TASK_NAME = "rgb_video_to_publisher_relative_depth"
PIPELINE_NAME = TASK_ID + "_" + TASK_NAME + "_data-pipeline"
VERSION = "0.2.0"
SOURCE_REPOSITORY = "JackAILab/OpenUni"
SOURCE_REVISION = "42d4104ea4be041773ed85c3d1c953e3b7313c34"
STORAGE_NAMESPACE = "intake-nine-gateb-20260921/" + TASK_ID + "_" + TASK_NAME
PROMPT = (
    "Convert this RGB video segment into the publisher-style relative-depth appearance "
    "video of the same scene. Preserve the viewpoint, objects, motion, frame order, "
    "and the publisher's continuous color mapping. Keep every segment frame aligned "
    "one-to-one. The colors encode relative depth appearance, not metric distance or "
    "sensor ground truth. Do not crop, recolor, sharpen, threshold, normalize per "
    "frame, add annotations, or predict future frames."
)
RAW_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/" + STORAGE_NAMESPACE + "/"
FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
