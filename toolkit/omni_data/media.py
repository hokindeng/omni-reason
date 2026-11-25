"""Small RGB media utilities, using an installed FFmpeg rather than cloud services."""
from fractions import Fraction
from pathlib import Path
import json
import shutil
import struct
import subprocess
import zlib


def run(args, data=None):
    result = subprocess.run(args, input=data, capture_output=True, timeout=120)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors='replace')[-2000:])
    return result.stdout


def doctor():
    for binary in ['ffmpeg', 'ffprobe']:
        if not shutil.which(binary):
            raise ValueError(f'{binary} is required on PATH')
    encoders = run(['ffmpeg', '-hide_banner', '-encoders']).decode()
    if 'libx264 ' not in encoders:
        raise ValueError('FFmpeg requires the libx264 encoder')
    return {'python_dependency': 'standard library only',
            'ffmpeg': run(['ffmpeg', '-version']).decode().splitlines()[0],
            'ffprobe': run(['ffprobe', '-version']).decode().splitlines()[0]}


def encode_video(frames, width, height, fps):
    if not frames or any(len(f) != width * height * 3 for f in frames):
        raise ValueError('RGB frame dimensions disagree')
    return run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0',
                '-an', '-map_metadata', '-1', '-c:v', 'libx264', '-threads', '1',
                '-preset', 'medium', '-crf', '16', '-pix_fmt', 'yuv420p',
                '-fflags', '+bitexact', '-flags:v', '+bitexact',
                '-movflags', 'frag_keyframe+empty_moov', '-f', 'mp4', 'pipe:1'], b''.join(frames))


def probe(path):
    obj = json.loads(run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                         '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames', '-of', 'json', str(path)]))
    streams = obj.get('streams', [])
    if len(streams) != 1:
        raise ValueError(f'no video stream: {path.name}')
    s = streams[0]
    return {'width': int(s['width']), 'height': int(s['height']),
            'fps': float(Fraction(s['avg_frame_rate'])), 'num_frames': int(s['nb_read_frames'])}


def decode(path, width, height):
    raw = run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'])
    size = width * height * 3
    if not raw or len(raw) % size:
        raise ValueError(f'invalid decoded shape: {path.name}')
    return [raw[i:i + size] for i in range(0, len(raw), size)]


def png(rgb, width, height):
    if len(rgb) != width * height * 3:
        raise ValueError('PNG dimensions disagree')
    def chunk(kind, data):
        return struct.pack('!I', len(data)) + kind + data + struct.pack('!I', zlib.crc32(kind + data) & 0xffffffff)
    scan = b''.join(b'\x00' + rgb[y * width * 3:(y + 1) * width * 3] for y in range(height))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(scan)) + chunk(b'IEND', b''))
