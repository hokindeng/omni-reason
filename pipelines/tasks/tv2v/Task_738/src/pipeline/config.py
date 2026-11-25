from pathlib import Path
TASK_ID = 'Task_738'
TASK_NAME = 'compressed_text_video_restoration'
PIPELINE_NAME = 'task738_compressed_text_video_restoration'
VERSION = '0.3.0'
ROOT = Path(__file__).resolve().parents[2]
REVISION = 'dcda135074323ef78c6595b8ec6166946c5be933'
RAW_PREFIX = f'raw/taxonomy/{TASK_ID}_{TASK_NAME}_data-pipeline/source/{REVISION}/'
CRF = 42
INPUT_TARGET_MIN_AVG_PSNR_DB = 28.0
INPUT_TARGET_MAX_AVG_PSNR_DB = 42.0
REVIEW_INPUT_TARGET_MAX_AVG_PSNR_DB = 40.0
PROMPT = 'Reduce compression artifacts and restore clear text edges throughout the video. Preserve the original wording, layout, colors, objects, motion, and timing.\n'
