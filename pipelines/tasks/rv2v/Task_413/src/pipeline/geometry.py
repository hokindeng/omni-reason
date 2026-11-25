"""Native geometry of the pinned publisher release, never a resize policy."""
from .config import SUBSETS

def native_size(subset, stream):
    if subset not in SUBSETS or stream not in ('agentview_rgb', 'eye_in_hand_rgb'):
        raise ValueError('unknown publisher camera identity')
    edge = 1024 if subset.endswith('-soft') and stream == 'agentview_rgb' else 512
    return edge, edge
