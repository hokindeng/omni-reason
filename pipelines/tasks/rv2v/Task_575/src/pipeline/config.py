"""Task-wide source, palette and rendering contract."""
from pathlib import Path
from .palette import PALETTE_VERSION, build_prompt

TASK_ID = 'Task_575'
TASK_NAME = 'vipseg_temporally_consistent_video_panoptic_segmentation'
VERSION = '0.3.1'
FPS = 5
ROOT = Path(__file__).resolve().parents[2]
RAW_URI = ('s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/'
           'Task_144_video_instance_identity_tracking_data-pipeline/archives/VIPSeg_20220621.zip')
RAW_VERSION = 'tJHmfewfm06qRdTtAzsKpRBaj3UuQluH'
RAW_BYTES = 15566991360
RAW_SHA256 = 'ed01d565026dfc4a5ba25f02ef5ecdbbc27e93c8546b3a1a79d8dda0b78c5811'
INVENTORY_SHA256 = 'e024c9c4c7437afd93f00a56809366d75a09429d8a1dc5d0365a09e7a067e3ad'
PROMPT = build_prompt()
