"""Read the complete inference inputs; never read or return Target or audit-only labels."""
import hashlib
import json
from pathlib import Path

from core.base import validate_metadata
from .color_reference import REFERENCE_PATH, validate_color_reference
from .config import PROMPT, TASK_ID, TASK_NAME


def load_model_inputs(sample_directory):
    root = Path(sample_directory).resolve()
    metadata = json.loads((root / 'metadata.json').read_text())
    validate_metadata(metadata, sample_id=root.name)
    if metadata['task'] != {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'rv2v'}:
        raise ValueError('Unexpected task input')
    assets = metadata['reference']['assets']
    if len(assets) != 1 or assets[0]['path'] != REFERENCE_PATH or assets[0]['mime_type'] != 'application/json':
        raise ValueError('This task requires the complete color_map.json Reference')
    path = root / REFERENCE_PATH
    if path.is_symlink() or (root / 'reference').is_symlink():
        raise ValueError('Reference must be a local regular input')
    data = path.read_bytes()
    if len(data) != assets[0]['bytes'] or hashlib.sha256(data).hexdigest() != assets[0]['sha256']:
        raise ValueError('Reference bytes differ from declared input identity')
    reference = json.loads(data)
    validate_color_reference(reference)
    if reference['video'] != {k: metadata['media']['input'][k] for k in ('width', 'height', 'fps', 'num_frames')}:
        raise ValueError('Reference is not aligned to this Input video')
    prompt = (root / 'prompt.txt').read_text()
    if prompt != PROMPT:
        raise ValueError('Prompt differs from this task version')
    video = root / 'input_video.mp4'
    if not video.is_file() or video.is_symlink() or video.stat().st_size == 0:
        raise ValueError('Missing Input video')
    return {'input_video': str(video), 'prompt': prompt, 'reference_text': data.decode('utf-8')}
