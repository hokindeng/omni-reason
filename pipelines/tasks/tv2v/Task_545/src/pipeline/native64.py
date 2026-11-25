"""Native 64-frame action/coordination overlays using retained MultiSports GT.

Only offline Target construction consumes GT. No GT, Reference, or source ID
is an inference input. Missing labels are never filled with fabricated actions.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.base import compute_sample_fingerprint, validate_metadata

TASK_ID = 'Task_545'
TASK_NAME = 'multi_person_sports_phase_coordination_visualization'
PIPELINE_NAME = 'volleyball_phase_coordination_overlay'
VERSION = '2.2.0'
FRAMES = 64
FPS = 25
GT_SHA256 = 'e6579fb0986713c0a681dd0abef2475eedb416915706b69c3e8580f501a46942'
PALETTE = ((50, 210, 240), (245, 180, 60), (130, 225, 105),
           (225, 110, 230), (100, 165, 250), (245, 120, 100))
PROMPT = (
    "Visualize the players' actions and timing in this volleyball clip. "
    "Keep the original footage, resolution, 64 frames, and 25 FPS timing. "
    "As each action occurs, draw a colored box around the player and place a "
    "black-backed label beside it with a short ID, such as P01, and the current "
    "action name in white text, such as block, spike, or second pass. "
    "Use a consistent ID and color for each action track. "
    "Add a compact timeline at the bottom with one row per ID, matching colored "
    "bars for the action intervals, a time axis in seconds, and a thin white "
    "cursor showing the current frame."
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


class NumericUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name in ('_reconstruct', 'scalar'):
            return getattr(np.core.multiarray, name)
        if module == 'numpy' and name in ('ndarray', 'dtype'):
            return getattr(np, name)
        if module == '_codecs' and name == 'encode':
            import codecs
            return codecs.encode
        raise pickle.UnpicklingError(f'unsupported pickle global: {module}.{name}')


def load_gt(path: Path) -> dict:
    if sha256(path) != GT_SHA256:
        raise ValueError('GT differs from exact retained source')
    return NumericUnpickler(io.BytesIO(path.read_bytes()), encoding='latin1').load()


def tubes_for_video(gt: dict, video: str) -> list[dict]:
    result = []
    height, width = map(int, gt['resolution'][video])
    n = int(gt['nframes'][video])
    for label, tubes in sorted(gt['gttubes'][video].items()):
        for ordinal, raw in enumerate(tubes):
            a = np.asarray(raw, dtype=np.float64)
            if a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all():
                raise ValueError('invalid tube shape or numeric value')
            f = a[:, 0].astype(int)
            if not np.array_equal(f, a[:, 0]) or (f < 1).any() or (f > n).any() or (np.diff(f) != 1).any():
                raise ValueError('GT frame indexes are not consecutive, unique and in range')
            if (a[:, 3] <= a[:, 1]).any() or (a[:, 4] <= a[:, 2]).any():
                raise ValueError('invalid GT box')
            if (a[:, 1:3] < -1).any() or (a[:, 3] > width + 1).any() or (a[:, 4] > height + 1).any():
                raise ValueError('GT coordinates outside source geometry')
            result.append({'label': str(gt['labels'][int(label)]), 'label_id': int(label),
                           'ordinal': ordinal, 'start': int(f[0]), 'end': int(f[-1]),
                           'boxes': {int(row[0]): tuple(map(float, row[1:])) for row in a}})
    return sorted(result, key=lambda t: (t['start'], t['boxes'][t['start']][0], t['label_id'], t['ordinal']))


def box_iou(a, b) -> float:
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.


def same_actor(a, b) -> bool:
    shared = sorted(set(a['boxes']) & set(b['boxes']))
    # Merge only independently annotated tubes that overlap in time and agree
    # spatially throughout the overlap. Never extrapolate an identity across gaps.
    return len(shared) >= 3 and min(box_iou(a['boxes'][f], b['boxes'][f]) for f in shared) >= .85


def actors_in_window(tubes: list[dict], start: int) -> list[list[dict]]:
    end = start + FRAMES - 1
    groups = []
    for tube in tubes:
        if tube['end'] < start or tube['start'] > end:
            continue
        for group in groups:
            if all(same_actor(tube, member) for member in group):
                group.append(tube)
                break
        else:
            groups.append([tube])
    def order(group):
        visible = [(f, b) for t in group for f, b in t['boxes'].items() if start <= f <= end]
        first = min(f for f, _ in visible)
        box = next(b for f, b in visible if f == first)
        return first, (box[0]+box[2])/2, (box[1]+box[3])/2, group[0]['label_id']
    return sorted(groups, key=order)


def window_facts(tubes: list[dict], start: int) -> dict:
    groups = actors_in_window(tubes, start)
    counts = [sum(any(f in t['boxes'] for t in g) for g in groups) for f in range(start, start+FRAMES)]
    return {'actor_segments': len(groups), 'multi_actor_frames': sum(c >= 2 for c in counts),
            'annotated_frames': sum(c > 0 for c in counts),
            'actions': sorted({t['label'] for g in groups for t in g}),
            'observed_onsets': sum(start < t['start'] <= start+FRAMES-1 for g in groups for t in g)}


def candidate_windows(gt: dict, qualified_sources: dict, stride: int = 8, limit: int = 5000) -> list[dict]:
    train, val = set(gt['train_videos'][0]), set(gt['test_videos'][0])
    queues = {}
    for video in sorted(qualified_sources):
        source = qualified_sources[video]
        if not source.get('qualified'):
            continue
        if video not in train | val:
            raise ValueError('source outside official labeled splits')
        tubes = tubes_for_video(gt, video)
        rows = []
        for start in range(1, int(gt['nframes'][video])-FRAMES+2, stride):
            end = start+FRAMES-1
            if any(start < cut <= end for cut in source['cut_frames']):
                continue
            facts = window_facts(tubes, start)
            if facts['multi_actor_frames'] < 4:
                continue
            rows.append({'video': video, 'start': start, 'end': end,
                         'split': 'train' if video in train else 'val', **facts})
        if rows:
            queues[video] = rows
    # Source round-robin prevents first-N from taking only early videos. The
    # complete sorted source census defines ordinals before any media rendering.
    result = []
    for i in range(max(map(len, queues.values()), default=0)):
        for video in sorted(queues):
            if i < len(queues[video]):
                result.append(queues[video][i])
                if len(result) == limit:
                    return result
    return result


def decode_window(path: Path, start: int, width: int, height: int) -> list[np.ndarray]:
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1', '-i', str(path),
               '-map', '0:v:0', '-vf', f'select=between(n\\,{start-1}\\,{start+FRAMES-2})',
               '-vsync', '0', '-frames:v', str(FRAMES), '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-threads', '1', 'pipe:1']
    raw = subprocess.check_output(command, timeout=180)
    expected = FRAMES*width*height*3
    if len(raw) != expected:
        raise ValueError(f'native frame extraction expected {expected} bytes, got {len(raw)}')
    return list(np.frombuffer(raw, np.uint8).reshape(FRAMES, height, width, 3))



def render_target(frames, tubes, start):
    from .readable_overlay import render
    groups = actors_in_window(tubes, start)
    return render(frames, groups, start, FPS, PALETTE)

def encode(frames, path):
    height,width=frames[0].shape[:2]
    args=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
          '-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-crf','0','-preset','fast','-pix_fmt','yuv420p','-threads','1','-movflags','+faststart',str(path)]
    p=subprocess.Popen(args,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for frame in frames:p.stdin.write(np.asarray(frame,np.uint8).tobytes())
        p.stdin.close();error=p.stderr.read();p.stderr.close()
    except BaseException:
        p.kill();p.wait();raise
    if p.wait():raise RuntimeError(error.decode())


def encoding_reference_rgb(frames):
    height,width=frames[0].shape[:2]
    raw=b''.join(np.asarray(f,np.uint8).tobytes() for f in frames)
    return subprocess.check_output(['ffmpeg','-nostdin','-v','error','-filter_threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(FPS),'-i','pipe:0','-vf','format=yuv420p,format=rgb24','-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'],input=raw)


def generate_sample(candidate, source, gt, raw_root, output_root, commit, catalog_sha):
    start=candidate['start'];video=candidate['video'];height,width=map(int,gt['resolution'][video])
    path=raw_root/'media'/(video+'.mp4')
    if sha256(path)!=source['sha256']:raise ValueError('retained source drift')
    frames=decode_window(path,start,width,height)
    tubes=tubes_for_video(gt,video);targets=render_target(frames,tubes,start)
    sid=f"{TASK_ID}_{TASK_NAME}_{Path(video).name}_f{start:06d}_{start+FRAMES-1:06d}"
    media={r:{'file':r+'_video.mp4','width':width,'height':height,'fps':FPS,'num_frames':FRAMES} for r in ['input','target']}
    metadata={'schema_version':'1.2','sample_id':sid,'task':{'id':TASK_ID,'name':TASK_NAME,'modality':'v2v'},
       'source':{'dataset':'MultiSports','split':candidate['split'],'sample_id':f'{video}/{start}-{start+FRAMES-1}',
                 'uri':source['archive_uri']}, 'media':media,
       'pipeline':{'name':PIPELINE_NAME,'version':VERSION,'commit':commit},
       'optional':{'reference_used':False,'source_video':video,'source_frame_start':start,'source_frame_end':start+FRAMES-1,
                   'source_video_sha256':source['sha256'],'source_archive_version_id':source['archive_version_id'],
                   'source_archive_member':video+'.mp4','annotation_sha256':GT_SHA256,'catalog_sha256':catalog_sha,
                   'source_window_rgb_sha256':hashlib.sha256(b''.join(f.tobytes() for f in frames)).hexdigest(),
                   'input_decoded_rgb_sha256':hashlib.sha256(encoding_reference_rgb(frames)).hexdigest(),
                   'target_decoded_rgb_sha256':hashlib.sha256(encoding_reference_rgb(targets)).hexdigest(),
                   'encoding':'H.264 lossless YUV420, faststart; RGB-to-YUV420 color conversion is explicit and not RGB-pixel-lossless; native geometry,64frames and25FPS unchanged',
                   'window_facts':window_facts(tubes,start),'native_timing':'64 consecutive native frames at 25 FPS',
                   'identity_policy':'anonymous clip-local annotation track segments, first-visible left-to-right; temporal/spatial-overlap proof for merges; no gap stitching or global identity',
                   'label_policy':'official per-frame action boxes; missing annotation remains unlabeled; co-actions are observed individual labels, not an official tactical group label',
                   'phase_policy':'observed action intervals clipped to the visible window; no inferred preparation/execution/recovery phases and no relative-onset statistic',
                   'overlay_policy':'simple-actions/1; ID and current action badges only on active annotation frames; narrow per-ID interval timeline with a current-frame cursor; no aggregate header, motion proxy, coordination score, or onset offset; native geometry and timing retained',
                   'license':'CC BY-NC 4.0; source creator attribution: Li et al., MultiSports, ICCV 2021'},
       'identity':{'sample_fingerprint':''}}
    metadata['identity']['sample_fingerprint']=compute_sample_fingerprint(metadata)
    validate_metadata(metadata,sample_id=sid,expected_commit=commit,require_1_2=True)
    destination=output_root/sid;expected={'input_video.mp4','target_video.mp4','metadata.json','prompt.txt'}
    if destination.exists():
        if {p.name for p in destination.iterdir()} != expected:raise FileExistsError('incomplete or extra-file output')
        if json.loads((destination/'metadata.json').read_text())!=metadata or (destination/'prompt.txt').read_text()!=PROMPT+'\n':raise FileExistsError('metadata or Prompt drift')
        for role in ('input','target'):
            decoded=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-threads','1','-i',str(destination/(role+'_video.mp4')),'-pix_fmt','rgb24','-f','rawvideo','-threads','1','pipe:1'])
            if hashlib.sha256(decoded).hexdigest()!=metadata['optional'][role+'_decoded_rgb_sha256']:raise FileExistsError('decoded media drift')
        return sid
    output_root.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.'+sid+'-',dir=output_root))
    try:
        encode(frames,tmp/'input_video.mp4');encode(targets,tmp/'target_video.mp4')
        (tmp/'prompt.txt').write_text(PROMPT+'\n');(tmp/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        os.rename(tmp,destination)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return sid
