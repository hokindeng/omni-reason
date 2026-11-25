"""Task-independent four-file integrity, media inspection and safe publication."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import cv2

from .base import validate_metadata

FILES = ('input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect_video(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f'Cannot open {path.name}')
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    advertised_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape != (height, width, 3):
                raise ValueError('Inconsistent decoded geometry')
            count += 1
    finally:
        capture.release()
    if min(width, height, fps, count) <= 0 or count != advertised_count:
        raise ValueError('Invalid or truncated video')
    return dict(file=path.name, width=width, height=height, fps=fps, num_frames=count)


def validate_sample(path: Path, commit: str) -> dict:
    if path.is_symlink() or set(p.name for p in path.iterdir()) != set(FILES):
        raise ValueError('Expected exactly four canonical files')
    for name in FILES:
        p = path / name
        if p.is_symlink() or not p.is_file() or p.stat().st_size == 0:
            raise ValueError('Invalid sample payload')
    metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    validate_metadata(metadata, sample_id=path.name, expected_commit=commit, require_1_2=True)
    if not (path / 'prompt.txt').read_text(encoding='utf-8').strip():
        raise ValueError('Empty prompt')
    for role in ('input', 'target'):
        observed = inspect_video(path / f'{role}_video.mp4')
        if observed != metadata['media'][role]:
            raise ValueError(f'{role} media differs from its metadata')
    return {'sample_id': path.name, 'sha256': {name: sha256(path / name) for name in FILES},
            'bytes': {name: (path / name).stat().st_size for name in FILES}}


def publish_directory(staging: Path, destination: Path) -> None:
    """Caller holds its run lock. Never replace an existing sample directory."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    os.rename(staging, destination)


def write_once(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        # Atomic, exclusive publication: an interrupted write cannot leave a partial receipt.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
