"""Frame/PTS inspection and exact contiguous-frame selection; no FPS conversion."""
import bisect
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def probe(path):
    p = subprocess.run([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_streams', '-show_frames', '-show_entries',
        'stream=width,height,avg_frame_rate,time_base,pix_fmt,duration:'
        'frame=best_effort_timestamp_time,pkt_duration_time', '-of', 'json', str(path)
    ], check=True, capture_output=True, text=True, timeout=180)
    data = json.loads(p.stdout)
    stream = data['streams'][0]
    frames = data['frames']
    pts = [float(f['best_effort_timestamp_time']) for f in frames]
    if len(pts) < 2 or any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError('invalid or nonmonotonic decoded frame PTS')
    last_duration = float(frames[-1].get('pkt_duration_time', 0))
    if last_duration <= 0:
        raise ValueError('unknown final frame duration')
    return dict(width=stream['width'], height=stream['height'],
                fps=float(Fraction(stream['avg_frame_rate'])),
                time_base=stream['time_base'], num_frames=len(pts), pts=pts,
                duration=pts[-1] + last_duration - pts[0],
                pts_end=pts[-1] + last_duration)


def frame_ranges(info, tau):
    boundaries = [tau - 2.5, tau - .5, tau + 2.5]
    if info['pts'][0] > boundaries[0] or info['pts_end'] < boundaries[2]:
        raise ValueError('requested source window is incomplete; padding forbidden')
    indices = [bisect.bisect_left(info['pts'], t) for t in boundaries]
    if not 0 <= indices[0] < indices[1] < indices[2] <= info['num_frames']:
        raise ValueError('invalid contiguous frame ranges')
    return indices


def encode_window(source, output, start, end, info):
    # trim selects every decoded source frame in the half-open integer range.
    # setpts changes only the origin. passthrough retains the source PTS deltas.
    timescale = Fraction(info['time_base']).denominator
    subprocess.run([
        'ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-n', '-threads', '1',
        '-noautorotate', '-i', str(source), '-map', '0:v:0', '-an', '-sn', '-dn',
        '-vf', f'trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS',
        '-vsync', '0', '-enc_time_base', '-1', '-c:v', 'libx264', '-threads', '1',
        '-preset', 'medium', '-crf', '14', '-pix_fmt', 'yuv420p',
        '-map_metadata', '-1', '-video_track_timescale', str(timescale),
        '-movflags', '+faststart', str(output)
    ], check=True, capture_output=True, timeout=180)


def rgb_frames(path, width, height, start=None, end=None):
    command = ['ffmpeg', '-v', 'error', '-xerror', '-threads', '1',
               '-noautorotate', '-i', str(path), '-map', '0:v:0', '-an']
    if start is not None:
        command += ['-vf', f'trim=start_frame={start}:end_frame={end}']
    command += ['-vsync', '0', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-']
    result = subprocess.run(command, check=True, capture_output=True, timeout=180)
    size = width * height * 3
    if len(result.stdout) % size:
        raise ValueError('truncated decoded RGB')
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, height, width, 3)


def audit_window(source, output, start, end, original):
    actual = probe(output)
    if (actual['width'], actual['height'], actual['num_frames']) != (
            original['width'], original['height'], end - start):
        raise ValueError('output frame count or dimensions differ from source window')
    expected_pts = [t - original['pts'][start] for t in original['pts'][start:end]]
    tolerance = max(float(Fraction(original['time_base'])), 1e-6) * 2 + 1e-6
    if max(abs(a - b) for a, b in zip(actual['pts'], expected_pts)) > tolerance:
        raise ValueError('output altered frame time intervals')
    before = rgb_frames(source, original['width'], original['height'], start, end)
    after = rgb_frames(output, actual['width'], actual['height'])
    if before.shape != after.shape:
        raise ValueError('decoded frame alignment differs')
    errors = np.abs(before.astype(np.int16) - after.astype(np.int16)).mean(axis=(1, 2, 3))
    # H.264 is a declared lossy transport, not new temporal content. Check every
    # output frame against its paired source frame, not just a montage.
    if float(errors.max()) > 6:
        raise ValueError('source/output RGB discrepancy exceeds bounded transport loss')
    return actual, dict(source_frame_range=[start, end], output_frames=len(after),
                        max_frame_rgb_mae=float(errors.max()),
                        mean_frame_rgb_mae=float(errors.mean()),
                        max_pts_error_seconds=max(abs(a - b) for a, b in zip(actual['pts'], expected_pts)),
                        decoded_rgb_sha256=hashlib.sha256(after.tobytes()).hexdigest())
