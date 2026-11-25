"""Frozen Task_742 media and source contract."""

TASK_ID = "Task_742"
TASK_NAME = "synthetic_rgb_to_metric_depth_video"
PIPELINE_NAME = TASK_NAME + "_data-pipeline"
VERSION = "0.1.0"
DATASET = "stereo-dataset/stereo-dataset"
REVISION = "ae4aad824b88e7076172d8901cbe70fd649583bc"
FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")
WIDTH = 1280
HEIGHT = 1280
NUM_FRAMES = 81
FPS = 15
PROMPT = (
    "Convert the complete RGB input video into the publisher-aligned metric optical-axis depth "
    "visualization. Preserve all 81 frame indices, camera view, geometry, temporal order, and "
    "15 fps playback. Use one fixed logarithmic metric scale for every sample: stored uint16 "
    "value 0 is invalid/black; for v>0, depth_m=0.1*(50000**((v-1)/65534)); map the stored "
    "log-depth code monotonically to fixed grayscale, with nearer valid surfaces darker and "
    "farther surfaces lighter. Do not normalize per frame or infer alignment from container "
    "timestamps.\n"
)
