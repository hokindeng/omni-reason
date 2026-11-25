"""Fixed physical transforms and deterministic, independently checked video encoding."""
import hashlib
import json
import struct
import subprocess

import numpy as np

from .config import AIA_LOG_CLIP_DN_S, FPS, FRAME_COUNT, HMI_ASINH_SCALE_G, HMI_CLIP_G, SIZE


def input_rgb(frames):
    a = np.stack(frames, axis=-1)
    if a.shape != (SIZE, SIZE, 3) or not np.isfinite(a).all():
        raise ValueError('invalid HMI frame')
    norm = np.arcsinh(a / HMI_ASINH_SCALE_G) / np.arcsinh(HMI_CLIP_G / HMI_ASINH_SCALE_G)
    rgb = np.clip((norm + 1) * 127.5, 0, 255).astype(np.uint8)
    # Publisher's off-disk fill is zero in all three components. This jointly
    # zero mask is part of the fixed display contract; individual zeros remain
    # valid physical values and map to the corresponding channel midpoint.
    rgb[np.all(a == 0, axis=-1)] = 0
    return rgb


def target_rgb(frame):
    if frame.shape != (SIZE, SIZE) or not np.isfinite(frame).all() or frame.min() < 0:
        raise ValueError('invalid AIA frame')
    grey = np.clip(np.log1p(frame) / np.log1p(AIA_LOG_CLIP_DN_S) * 255, 0, 255).astype(np.uint8)
    return np.repeat(grey[:, :, None], 3, axis=2)


def encode(path, frames):
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo',
               '-pix_fmt', 'rgb24', '-s', f'{SIZE}x{SIZE}', '-r', str(FPS),
               '-i', 'pipe:0', '-an', '-map_metadata', '-1', '-c:v', 'libx264',
               '-threads', '1', '-preset', 'medium', '-crf', '18',
               '-vf', 'scale=out_color_matrix=bt709:out_range=tv',
               '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709',
               '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
               '-movflags', '+faststart', str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    count = 0
    try:
        for frame in frames:
            if frame.shape != (SIZE, SIZE, 3) or frame.dtype != np.uint8:
                raise ValueError('renderer did not produce a canonical RGB frame')
            process.stdin.write(frame.tobytes())
            count += 1
        process.stdin.close()
        error = process.stderr.read().decode()
        if process.wait() or count != FRAME_COUNT:
            raise ValueError(f'encoding failed or wrong frame count: {count}; {error}')
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        process.stderr.close()
        if not process.stdin.closed:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
    return inspect_video(path)


def inspect_video(path):
    result = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-show_format',
        '-of', 'json', str(path)], text=True))
    streams = result['streams']
    if len(streams) != 1:
        raise ValueError('video must contain one video stream and no audio')
    s = streams[0]
    if (s['codec_name'], s['pix_fmt'], s['width'], s['height'],
            s['r_frame_rate'], int(s['nb_read_frames'])) != (
            'h264', 'yuv420p', SIZE, SIZE, f'{FPS}/1', FRAME_COUNT):
        raise ValueError('encoded media properties violate task contract')
    if (s.get('codec_type') != 'video' or s.get('avg_frame_rate') != f'{FPS}/1'
            or s.get('color_range') != 'tv'
            or any(s.get(k) != 'bt709' for k in ('color_space', 'color_transfer', 'color_primaries'))):
        raise ValueError('encoded timing or declared color interpretation differs')
    if abs(float(result['format']['duration']) - FRAME_COUNT / FPS) > 0.001:
        raise ValueError('encoded duration mismatch')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(path),
                    '-f', 'null', '-'], check=True, capture_output=True)
    body = path.read_bytes()
    position = 0
    boxes = []
    while position < len(body):
        if position + 8 > len(body):
            raise ValueError('truncated MP4 box header')
        size, kind = struct.unpack_from('>I4s', body, position)
        header = 8
        if size == 1:
            if position + 16 > len(body):
                raise ValueError('truncated extended MP4 box header')
            size = struct.unpack_from('>Q', body, position + 8)[0]
            header = 16
        elif size == 0:
            size = len(body) - position
        if size < header or position + size > len(body):
            raise ValueError('invalid MP4 box length')
        boxes.append(kind)
        position += size
    if b'moov' not in boxes or b'mdat' not in boxes or boxes.index(b'moov') > boxes.index(b'mdat'):
        raise ValueError('MP4 faststart check failed')
    return {'bytes': len(body), 'sha256': hashlib.sha256(body).hexdigest(),
            'ffprobe': result, 'full_decode': 'PASS'}
