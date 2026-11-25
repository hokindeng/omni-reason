"""Bounded-memory paired H.264 generation from immutable real-video sources."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np

from core.base import compute_sample_fingerprint, validate_metadata
from .config import CompositeProfile, TASK_ID, TASK_NAME
from .cvbs import simulate_composite_artifacts

PROMPT = 'Remove composite-video dot crawl, cross-colour and cross-luma artifacts while preserving the source content, motion, framing and timing.'
FILES = {'input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def writer(path, width, height, fps):
    return subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-n', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
        '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'medium', '-crf', '12',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path),
    ], stdin=subprocess.PIPE)


def generate_candidate(candidate, source_root, output_root, commit):
    source = Path(source_root) / candidate['video']
    if sha(source) != candidate['sha256']:
        raise ValueError('source SHA-256 mismatch')
    sid = f'{TASK_ID}_{TASK_NAME}_{candidate["ordinal"]:09d}'
    output_root = Path(output_root)
    destination = output_root / sid
    if destination.exists() and {p.name for p in destination.iterdir()} != FILES:
        raise ValueError('existing sample is incomplete or contains extra files')
    output_root.mkdir(parents=True, exist_ok=True)
    profile = CompositeProfile.for_standard(candidate['standard'])
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not capture.isOpened() or fps <= 0 or width % 2 or height % 2:
        raise ValueError('invalid source video')
    for _ in range(candidate['start_frame']):
        if not capture.read()[0]:
            raise ValueError('source shorter than start frame')
    with tempfile.TemporaryDirectory(prefix='.candidate-', dir=output_root) as temporary:
        tmp = Path(temporary)
        processes = [writer(tmp / f'{role}_video.mp4', width, height, fps)
                     for role in ('input', 'target')]
        try:
            for index in range(candidate['num_frames']):
                ok, bgr = capture.read()
                if not ok:
                    raise ValueError('source window truncated')
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                degraded = simulate_composite_artifacts(rgb, profile, candidate['start_frame'] + index)
                for proc, frame in zip(processes, (degraded, rgb)):
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        finally:
            capture.release()
            for proc in processes:
                proc.stdin.close()
            codes = [proc.wait() for proc in processes]
        if any(codes):
            raise RuntimeError('H.264 encoding failed')
        metadata = {
            'schema_version': '1.2', 'sample_id': sid,
            'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'v2v'},
            'source': {'dataset': 'nkp37/OpenVid-1M', 'split': 'train',
                       'sample_id': candidate['video'], 'uri': candidate['uri']},
            'media': {role: {'file': f'{role}_video.mp4', 'width': width, 'height': height,
                            'fps': fps, 'num_frames': candidate['num_frames']}
                      for role in ('input', 'target')},
            'pipeline': {'name': TASK_NAME, 'version': '0.2.1', 'commit': commit},
            'optional': {'source_sha256': candidate['sha256'],
                         'source_version_id': candidate['version_id'],
                         'start_frame': candidate['start_frame'],
                         'num_frames': candidate['num_frames'],
                         'composite_standard': profile.standard},
        }
        metadata['identity'] = {'sample_fingerprint': compute_sample_fingerprint(metadata)}
        validate_metadata(metadata, sample_id=sid, expected_commit=commit, require_1_2=True)
        (tmp / 'prompt.txt').write_text(PROMPT + '\n')
        (tmp / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        if destination.exists():
            if any(sha(tmp / name) != sha(destination / name) for name in FILES):
                raise ValueError('existing sample differs from deterministic candidate; no overwrite')
            return {'sample_id': sid, 'status': 'SKIPPED_VERIFIED'}
        destination.mkdir()
        for name in sorted(FILES):
            (tmp / name).rename(destination / name)
    return {'sample_id': sid, 'status': 'GENERATED'}
