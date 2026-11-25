"""Fixed metric rendering, deterministic encoding, and decoded-frame QC."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np

from . import config
from .intphys_source import decode


def metric_lut():
    # Integer rounding is explicit; identical depths always receive identical RGB.
    result = np.empty((65536, 3), dtype=np.uint8)
    for i in range(len(config.DEPTH_MM_KNOTS) - 1):
        left, right = config.DEPTH_MM_KNOTS[i:i + 2]
        span = right - left
        offset = np.arange(span + 1, dtype=np.int64)[:, None]
        a, b = np.array(config.RGB_KNOTS[i]), np.array(config.RGB_KNOTS[i + 1])
        result[left:right + 1] = ((a * (span - offset) + b * offset + span // 2) // span).astype(np.uint8)
    return result


LUT = metric_lut()


def source_frames(data, role):
    if role not in ('input', 'target'):
        raise ValueError('unknown media role')
    for index in config.FRAME_INDICES:
        yield decode(data, 'scene', index) if role == 'input' else LUT[decode(data, 'depth', index)]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def encode(path, frames):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-n',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '288x288',
               '-r', str(config.PRESENTATION_FPS), '-i', 'pipe:0',
               *config.ENCODE_OPTIONS, str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE)
    count = 0
    try:
        for frame in frames:
            if frame.shape != (288, 288, 3) or frame.dtype != np.uint8:
                raise ValueError('encoder received non-native RGB frame')
            process.stdin.write(frame.tobytes())
            count += 1
        process.stdin.close()
        error = process.stderr.read().decode(errors='replace')
        if process.wait() != 0:
            raise ValueError('encoder failed: ' + error)
        if count != 81:
            raise ValueError('encoder frame count mismatch')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stderr.close()


def audit_video(path, expected_frames):
    ffprobe = os.environ.get('TASK521_FFPROBE', 'ffprobe')
    probe = json.loads(subprocess.check_output([ffprobe, '-v', 'error', '-count_frames',
        '-show_streams', '-show_format', '-of', 'json', str(path)]))
    streams = probe['streams']
    if len(streams) != 1:
        raise ValueError('expected exactly one video stream and no audio')
    stream = streams[0]
    expected = {'codec_type': 'video', 'codec_name': 'h264', 'width': 288, 'height': 288,
                'pix_fmt': 'yuv420p', 'nb_read_frames': '81', 'avg_frame_rate': '25/1'}
    if any(stream.get(key) != value for key, value in expected.items()):
        raise ValueError('ffprobe media contract mismatch: ' + str(stream))
    if abs(float(stream['duration']) - 81 / 25) > 0.001:
        raise ValueError('unexpected presentation duration')
    process = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error',
        '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    maes = []
    decoded_digest = hashlib.sha256()
    try:
        for reference in expected_frames:
            payload = process.stdout.read(288 * 288 * 3)
            if len(payload) != 288 * 288 * 3:
                raise ValueError('early decoded EOF')
            decoded_digest.update(payload)
            frame = np.frombuffer(payload, dtype=np.uint8).reshape(288, 288, 3)
            maes.append(float(np.abs(frame.astype(np.int16) - reference.astype(np.int16)).mean()))
        if process.stdout.read(1):
            raise ValueError('extra decoded frame')
        error = process.stderr.read().decode(errors='replace')
        if process.wait() != 0:
            raise ValueError('decode failed: ' + error)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()
    if len(maes) != 81 or max(maes) > 4.0:
        raise ValueError('lossy encode exceeds fixed per-frame RGB MAE budget: ' + str(max(maes, default=-1)))
    return {'bytes': path.stat().st_size, 'sha256': sha256(path), 'decoded_rgb_sha256': decoded_digest.hexdigest(),
            'frames': len(maes), 'duration_seconds': 81 / 25, 'max_frame_rgb_mae': max(maes),
            'mean_frame_rgb_mae': float(np.mean(maes))}
