"""Native-mask-aware supervision: RGB display at void is not a background label."""
import numpy as np
from core.base import validate_metadata
from .source import FrozenSource
from .pipeline import make_metadata, sample_id

def native_supervision(metadata, cache_dir):
    validate_metadata(metadata, require_1_2=True)
    source = FrozenSource(cache_dir)
    matches = [c for c in source.audit['candidates'] if sample_id(c) == metadata['sample_id']]
    if len(matches) != 1: raise ValueError('unknown or ambiguous native query')
    candidate = matches[0]
    expected = make_metadata(candidate, source, metadata['pipeline']['commit'], metadata['media'])
    if metadata != expected: raise ValueError('source binding, stems, annotation hash or metadata drift')
    source.ensure_sequences([candidate])
    for stem, rgb, mask in source.frames(candidate):
        yield stem, rgb, mask == candidate['instance_id'], mask != 255

def masked_iou(predicted, foreground, valid):
    if predicted.dtype != np.bool_ or foreground.dtype != np.bool_ or valid.dtype != np.bool_ or predicted.shape != foreground.shape or predicted.shape != valid.shape:
        raise ValueError('IoU requires shape-matched boolean prediction/foreground/valid masks')
    if not valid.any(): return None
    union = np.count_nonzero((predicted | foreground) & valid)
    return float(np.count_nonzero(predicted & foreground & valid) / union) if union else 1.0

def masked_rgb_mae(predicted, target, valid):
    if predicted.shape != target.shape or predicted.ndim != 3 or predicted.shape[2] != 3 or valid.shape != predicted.shape[:2] or valid.dtype != np.bool_:
        raise ValueError('RGB loss requires aligned native valid support')
    if not valid.any(): return None
    return float(np.abs(predicted.astype(np.float64)-target.astype(np.float64))[valid].mean())
