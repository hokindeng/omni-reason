"""Bounded, deterministic paired video rendering from original publisher frames."""
import io
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .config import WIDTH, HEIGHT, FPS, FRAME_COUNT, TRAIL_LENGTH, POINT_RADIUS, TRAIL_WIDTH, TRACK_COUNT, QUERY_COLORS, REFERENCE_PATH
from .tracks import visible_window


def draw_tracks(image, xy, mask, ids, frame):
    target = image.copy()
    draw = ImageDraw.Draw(target)
    endpoints = []
    for col, publisher_id in enumerate(ids):
        if not mask[frame, col]:
            continue
        color = QUERY_COLORS[col]
        lo = frame
        while lo > max(0, frame - TRAIL_LENGTH + 1) and mask[lo - 1, col]:
            lo -= 1
        points = [tuple(map(float, point)) for point in xy[lo:frame + 1, col]]
        if len(points) > 1:
            draw.line(points, fill=color, width=TRAIL_WIDTH)
        x, y = points[-1]
        endpoints.append((x, y, color, col + 1))
    # Draw centers last so crossing trails cannot erase another query point.
    for x, y, color, rank in endpoints:
        draw.ellipse((x - POINT_RADIUS, y - POINT_RADIUS, x + POINT_RADIUS, y + POINT_RADIUS), fill=color, outline=(0, 0, 0), width=1)
    return target


def encoder(ffmpeg, output):
    return subprocess.Popen([str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s:v', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', 'pipe:0',
        '-an', '-map_metadata', '-1', '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709',
        '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-threads', '1', '-pix_fmt', 'yuv420p',
        '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
        '-movflags', '+faststart', str(output)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def probe_video(ffprobe, path):
    result = json.loads(subprocess.check_output([str(ffprobe), '-v', 'error', '-count_frames',
        '-show_streams', '-show_format', '-of', 'json', str(path)], text=True))
    streams = result['streams']
    if len(streams) != 1 or streams[0]['codec_type'] != 'video':
        raise ValueError('expected one video stream without audio')
    video = streams[0]
    if (video.get('codec_name'), video.get('pix_fmt'), video.get('width'), video.get('height'), int(video.get('nb_read_frames', 0))) != ('h264', 'yuv420p', WIDTH, HEIGHT, FRAME_COUNT):
        raise ValueError('encoded media contract mismatch')
    for key in ['r_frame_rate', 'avg_frame_rate']:
        numerator, denominator = map(int, video[key].split('/'))
        if numerator != FPS * denominator:
            raise ValueError('encoded frame rate mismatch')
    if abs(float(video['duration']) - FRAME_COUNT / FPS) > .001:
        raise ValueError('encoded duration mismatch')
    return {'width': WIDTH, 'height': HEIGHT, 'fps': FPS, 'num_frames': FRAME_COUNT,
            'duration_seconds': float(video['duration']), 'codec': 'h264', 'pixel_format': 'yuv420p', 'audio': False}


def render_pair(rgb_paths, data, candidate, original_size, output, ffmpeg, ffprobe):
    ids = candidate['selected_publisher_ids']
    source_xy, source_mask = visible_window(data, candidate['start'], *original_size)
    xy = np.array(source_xy[:, ids], dtype=np.float64, copy=True)
    mask = np.array(source_mask[:, ids], dtype=bool, copy=True)
    if len(ids) != TRACK_COUNT or len(set(ids)) != TRACK_COUNT or not mask[0].all():
        raise ValueError('invalid first-frame query set')
    xy[..., 0] *= WIDTH / original_size[0]
    xy[..., 1] *= HEIGHT / original_size[1]
    if len(rgb_paths) != FRAME_COUNT or len(set(rgb_paths)) != FRAME_COUNT:
        raise ValueError('input must contain 81 distinct publisher frame paths')
    processes = {role: encoder(ffmpeg, output / (role + '_video.mp4')) for role in ['input', 'target']}
    frame_hashes = {role: [] for role in processes}
    try:
        for frame, path in enumerate(rgb_paths):
            with Image.open(path) as source:
                if source.size != tuple(original_size):
                    raise ValueError('publisher frame geometry drift')
                image = source.convert('RGB').resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
            target = draw_tracks(image, xy, mask, ids, frame)
            for role, pixels in [('input', image.tobytes()), ('target', target.tobytes())]:
                frame_hashes[role].append(hashlib.sha256(pixels).hexdigest())
                processes[role].stdin.write(pixels)
        for process in processes.values():
            process.stdin.close()
        for role, process in processes.items():
            stderr = process.stderr.read().decode('utf-8', errors='replace')
            if process.wait() != 0:
                raise RuntimeError(role + ' encoder failed: ' + stderr)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stderr.close()
    return {role: {**probe_video(ffprobe, output / (role + '_video.mp4')),
                   'pre_encoding_rgb_sha256': frame_hashes[role]} for role in processes}


def reference_bytes(first_path, candidate, original_size):
    with Image.open(first_path) as source:
        if source.size != tuple(original_size):
            raise ValueError('reference source geometry mismatch')
        image = source.convert('RGB').resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    xy = np.asarray(candidate['query_positions'], dtype=np.float64)[None, ...]
    reference = draw_tracks(image, xy, np.ones((1, TRACK_COUNT), bool), candidate['selected_publisher_ids'], 0)
    stream = io.BytesIO()
    reference.save(stream, format='PNG', compress_level=9, optimize=False)
    return stream.getvalue()
