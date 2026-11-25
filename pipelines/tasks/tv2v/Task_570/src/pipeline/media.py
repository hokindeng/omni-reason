"""Fixed encoding, independent full decoding, and source distortion probes."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess

def encode(archive, sequence, output):
    cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s:v', '1280x720', '-framerate', '24', '-i', 'pipe:0',
           '-an', '-vf', 'scale=in_range=full:out_range=limited:out_color_matrix=bt709',
           '-c:v', 'libx264', '-preset', 'medium', '-crf', '1', '-threads', '1',
           '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709',
           '-color_primaries', 'bt709', '-color_trc', 'bt709', '-frames:v', '100',
           '-map_metadata', '-1', '-movflags', '+faststart', '-f', 'mp4', str(output)]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for index in range(100):
            process.stdin.write(archive.frame(sequence, index).tobytes())
        process.stdin.close()
        error = process.stderr.read().decode(errors='replace')
        if process.wait():
            raise ValueError('FFmpeg encoding failed: ' + error[-1500:])
    except BaseException:
        process.kill()
        process.wait()
        raise

def inspect_video(path):
    data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-show_format', '-of', 'json', str(path)], text=True))
    if len(data['streams']) != 1:
        raise ValueError('Video must contain exactly one video stream and no audio')
    s = data['streams'][0]
    if (s['codec_type'], s['codec_name'], s['pix_fmt'], s['width'], s['height'], int(s['nb_read_frames']), Fraction(s['avg_frame_rate']), Fraction(s['r_frame_rate'])) != ('video', 'h264', 'yuv420p', 1280, 720, 100, Fraction(24), Fraction(24)):
        raise ValueError('Video encoding/geometry/time properties differ')
    if abs(float(s['duration']) - 100/24) > 0.00001:
        raise ValueError('Video duration differs')
    if s.get('color_space') != 'bt709' or s.get('color_range') != 'tv':
        raise ValueError('Video color properties differ')
    decoded = subprocess.check_output(['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-i', str(path), '-map', '0:v:0', '-f', 'framemd5', '-'], text=True)
    rows = [line for line in decoded.splitlines() if line and not line.startswith('#')]
    if len(rows) != 100:
        raise ValueError('Full video decode frame count differs')
    hashes = [line.rsplit(',', 1)[1].strip() for line in rows]
    return {'width': 1280, 'height': 720, 'fps': 24, 'num_frames': 100,
            'duration_seconds': float(s['duration']), 'decoded_unique_frames': len(set(hashes)),
            'decoded_frame_hashes_sha256': hashlib.sha256('\n'.join(hashes).encode()).hexdigest()}

def distortion(path, archive, sequence):
    import numpy as np
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-i', str(path),
        '-vf', 'select=eq(n\\,0)+eq(n\\,49)+eq(n\\,99),scale=in_range=limited:out_range=full:in_color_matrix=bt709',
        '-vsync', '0', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape((3, 720, 1280, 3))
    rows = []
    for decoded, index in zip(frames, (0, 49, 99)):
        diff = decoded.astype(np.float32) - archive.frame(sequence, index).astype(np.float32)
        mse = float(np.square(diff).mean())
        rows.append({'frame': index, 'mae': float(np.abs(diff).mean()), 'psnr_db': float(10*np.log10(255**2/mse)) if mse else None})
    return rows
