import re
from pathlib import PurePosixPath
TASK_ID = 'Task_469'
TASK_NAME = 'reference_initialized_soccer_team_position_minimap_reconstruction'
SAMPLE_RE = re.compile(r'^Task_469_reference_initialized_soccer_team_position_minimap_reconstruction_[0-9]{9}$')

def validate_sample_id(sample_id):
    if not isinstance(sample_id, str) or not SAMPLE_RE.fullmatch(sample_id):
        raise ValueError('sample_id is not Task469-bound')

def validate_reference_path(path):
    p=PurePosixPath(path)
    if p.is_absolute() or len(p.parts)<2 or p.parts[0]!='reference' or any(x in ('','.','..') for x in p.parts):
        raise ValueError('unsafe Reference path')

def validate_contract(meta):
    validate_sample_id(meta['sample_id'])
    if meta['task'] != {'id':TASK_ID,'name':TASK_NAME,'modality':'rv2v'}:
        raise ValueError('wrong Task identity')
    if meta['optional']['reference_frame_indices'] != [0]:
        raise ValueError('Reference must be frame 0 only')
    for asset in meta['reference']['assets']:
        validate_reference_path(asset['path'])
        if not asset['sha256'] or asset['bytes'] <= 0: raise ValueError('invalid Reference identity')
    if any(meta['media'][role]['num_frames'] != 150 for role in ('input','target')):
        raise ValueError('Input/Target frame count mismatch')
