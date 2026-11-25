"""Frozen Task 697 source and transformation contract."""
from pathlib import Path

TASK_ID = 'Task_697'
TASK_NAME = 'pre_failure_unintentional_aftermath_continuation'
PIPELINE_NAME = TASK_ID + '_' + TASK_NAME + '_data-pipeline'
VERSION = '1.2.0'
ACCEPTED_SOURCE_COUNT = 508
MAX_FAILURE_VOTE_RANGE_SECONDS = 1.5
MIN_FULL_SAMPLES = 500
TASK_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = TASK_ROOT / 'src/pipeline/accepted_sources.json'
RAW_BUCKET = '__OMNI_TV2V_BUCKET__'
RAW_KEY = 'raw/taxonomy/Task_19_oops_reverse_video_data-pipeline/video_and_anns.tar.gz'
RAW_URI = 's3://' + RAW_BUCKET + '/' + RAW_KEY
RAW_VERSION = 'w4PhZ_5__AUh.1bzdM1nWFUyzlaphee8'
RAW_BYTES = 47904996151
RAW_SHA256 = 'cc4a504e0c9fabf6fb9fec9ba104e62aa194a6988ee1a1c166d3b3061feccaba'
ANNOTATION_SHA256 = 'bc3c4fe4639eb5378180ec793a4e1b73667693bb9dc32885fbdb4d375ac2a6f6'
PROMPT = 'Continue the video from its last frame in chronological order, showing the ongoing activity turning into an unintentional accident or failure and the immediate aftermath. Infer the specific event from the visible scene and motion, maintaining continuity of the subjects, objects, and setting.\n'
DOWNSTREAM_SPLIT = 'train'
LINEAGE_GROUP = 'oops-unresolved-lineage'
