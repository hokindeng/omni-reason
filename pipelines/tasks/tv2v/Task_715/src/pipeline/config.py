"""Frozen task constants; runtime paths never enter logical metadata."""
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[2]
TASK_ID = 'Task_715'
TASK_NAME = 'object_transformation_identity_segmentation'
VERSION = '1.0.0'
FPS = 5
PROMPT = ('Track the object marked by the yellow point in the first frame through the complete video. '
          'Highlight its annotated visible regions in red, including transformed pieces that retain its original identity. '
          'Preserve the scene and timeline; do not invent regions where the object is absent or its identity is ambiguous.')
GATE_B = ('10698_cut_paper', '1897_crush_can', '1933_tear_film', '3525_break_egg',
          '4112_mold_clay', '499_cut_onion', '584_peel_carrot', '6152_knead_dough')
SOURCE_BINDING = json.loads((ROOT / 'source_binding.json').read_text())
RENDER = {'fps': FPS, 'overlay_alpha': 0.5, 'overlay_rgb': [255, 0, 0],
          'rounding': 'half-up', 'void': 255, 'marker_outer_radius': 8,
          'marker_inner_radius': 6, 'codec': 'libx264', 'crf': 18,
          'preset': 'medium', 'threads': 1, 'pixel_format': 'yuv420p',
          'color': 'BT.709 limited output from full-range RGB',
          'geometry': 'native', 'timeline': 'complete native annotated sequence'}
def effective_config(selection):
    return {'task_id': TASK_ID, 'task_name': TASK_NAME, 'pipeline_version': VERSION,
            'source_binding': SOURCE_BINDING, 'selection': selection,
            'gate_b_native_queries': [[s, 1] for s in GATE_B] if selection == 'gate-b' else None,
            'render': RENDER}
def select_candidates(audit, selection='all', limit=None):
    candidates = audit['candidates']
    if selection == 'gate-b':
        candidates = [c for c in candidates if c['sequence'] in GATE_B and c['instance_id'] == 1]
        if len(candidates) != 8 or [c['sequence'] for c in candidates] != list(GATE_B):
            raise ValueError('frozen Gate B query set/order differs from complete audit')
    elif selection != 'all':
        raise ValueError('unknown selection')
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0 or limit > len(candidates):
            raise ValueError('num-samples must be positive and no greater than selected candidate count')
        candidates = candidates[:limit]
    return candidates
