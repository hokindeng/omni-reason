from __future__ import annotations
import json, re, zipfile
from pathlib import Path
from .config import ENVIRONMENT, DIFFICULTY, archive

FRAME_RE = re.compile(r"^(P\d{3})/[^/]+/(\d{6})_")

def index_archive(path: Path) -> dict[tuple[str, int], str]:
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            parts = name.split('/')
            if len(parts) < 4 or parts[0] != ENVIRONMENT or parts[1] != DIFFICULTY:
                continue
            match = FRAME_RE.match('/'.join(parts[2:]))
            if not match:
                continue
            key = (match.group(1), int(match.group(2)))
            if key in out:
                raise ValueError(f'duplicate frame: {key}')
            out[key] = name
    if not out:
        raise ValueError(f'no frames found in {path}')
    return out

def build_inventory(root: Path, output: Path) -> dict:
    indices = {m: index_archive(archive(root, m)) for m in ('image', 'depth', 'seg')}
    common = set.intersection(*(set(v) for v in indices.values()))
    if any(set(v) != common for v in indices.values()):
        raise ValueError('image/depth/seg frame sets differ')
    trajectories = {}
    for trajectory, frame_id in sorted(common):
        trajectories.setdefault(trajectory, []).append(frame_id)
    value = {'schema': 'task537-source-inventory/1', 'task_id': 'Task_537', 'task_name': 'semantic_depth_to_rgb_video_synthesis', 'frame_count': len(common), 'trajectories': {t: {'count': len(v), 'min': min(v), 'max': max(v)} for t, v in sorted(trajectories.items())}, 'frames': [{'trajectory': t, 'frame_id': f, 'image': indices['image'][(t, f)], 'depth': indices['depth'][(t, f)], 'seg': indices['seg'][(t, f)]} for t, f in sorted(common)]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, indent=2) + '\n')
    return value
