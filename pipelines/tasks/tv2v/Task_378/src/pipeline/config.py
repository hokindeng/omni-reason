TASK_ID = "Task_378"
TASK_NAME = "bounded_compression_degradation_video_restoration"
TASK_MODALITY = "v2v"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"
DATASET_NAME = "VidaForge/VidaForge-3M"
DATASET_REVISION = "7f36ccb3252b597607df734f87db5647f45746ca"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_378_bounded_compression_degradation_video_restoration_data-pipeline"
)
PROMPT = (
    "Remove the bounded H.264 compression degradation from this video segment. Restore "
    "the same scene, objects, motion, colors, geometry, frame order, frame rate, "
    "resolution, and timing without adding or removing content."
)
CRF_LADDER = (32, 36, 40)
SEGMENTATION_MODE = "B"
SEGMENT_FRAMES = 81
MIN_SOURCE_FRAMES = 10
TAIL_MERGE_MAX_FRAMES = 40
MAX_SEGMENT_DURATION_SEC = 30.0
MIN_PSNR_DB = 24.0
MIN_SSIM = 0.75
MAX_PSNR_DB = 42.0
EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}

FILTER = {
    "min_dimension_gte": 360,
    "duration_sec_gte": 3.0,
    "optical_score_gte": 0.9,
    "motion_score_gte": 0.1,
    "aesthetic_score_gte": 0.12,
    "text_score_gte": 0.9,
    "pdq_best_only": True,
    "cosmos_best_only": True,
    "watermark": "none",
    "tag_domain": "real_world",
    "excluded_subject_tags": ["person"],
}
