from pathlib import Path
import json

TASK_ROOT = Path(__file__).resolve().parents[2]
TASK_ID = 'Task_570'
TASK_NAME = 'motion_aware_video_exposure_blur_synthesis'
PREFIX = f'{TASK_ID}_{TASK_NAME}'
PROMPT = ('Add natural exposure motion blur consistent with the object and camera '
          'motion in this video. Preserve the scene content, motion paths, framing, '
          'colors, frame order, and timing.\n')
SOURCE_LOCK = json.loads((TASK_ROOT / 'config/source-lock.json').read_text())
ARCHIVES = {row['name']: row for row in SOURCE_LOCK['archives']}
ENCODING = {'width': 1280, 'height': 720, 'fps': 24, 'num_frames': 100,
            'codec': 'libx264', 'pixel_format': 'yuv420p', 'crf': 1,
            'preset': 'medium', 'threads': 1, 'color': 'bt709-limited'}

def candidates(num_samples=None, candidate_ids=None):
    if num_samples is not None and candidate_ids is not None:
        raise ValueError('Select first-N or explicit representative IDs, not both')
    if num_samples is not None and (type(num_samples) is not int or not 1 <= num_samples <= 270):
        raise ValueError('num-samples must be an integer from 1 through 270')
    if candidate_ids is not None:
        if not candidate_ids or any(type(i) is not int or not 0 <= i < 270 for i in candidate_ids):
            raise ValueError('candidate IDs must be integers from 0 through 269')
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError('Duplicate candidate IDs')
    selected = range(270 if num_samples is None else num_samples) if candidate_ids is None else sorted(candidate_ids)
    return [{'index': i, 'split': 'train' if i < 240 else 'val',
             'sequence': f'{i if i < 240 else i - 240:03d}',
             'sample_id': f'{PREFIX}_{i:09d}'} for i in selected]
