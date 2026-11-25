"""Native-resolution, quality-bounded OpenVid colorization construction."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

from core.base import compute_sample_fingerprint, validate_sample_directory

TASK_ID = 'Task_698'
TASK_NAME = 'reference_guided_video_colorization'
VERSION = '1.0.0'
PROMPT = ('Colorize the entire grayscale video using the provided RGB image of its first '
          'frame as the color reference. Keep the colors of people, objects, and the scene '
          'consistent with the reference and stable over time. Preserve all motion, camera '
          'movement, structure, frame timing, and resolution. Return the complete color video.\n')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(args):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed: {result.stderr.decode(errors="replace")[-4000:]}')
    return result.stdout


def probe(path):
    streams = json.loads(run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(path)]))['streams']
    videos = [s for s in streams if s['codec_type'] == 'video']
    if len(videos) != 1:
        raise ValueError('expected exactly one video stream')
    v = videos[0]
    fps = Fraction(v['avg_frame_rate'])
    if fps <= 0 or Fraction(v['r_frame_rate']) != fps:
        raise ValueError('nonconstant frame rate is outside the frozen admission contract')
    if v['pix_fmt'] != 'yuv420p' or v.get('color_transfer') in {'smpte2084', 'arib-std-b67'}:
        raise ValueError('expected 8-bit SDR yuv420p')
    if float(v['duration']) < 2:
        raise ValueError('source must last at least two seconds')
    if int(v['nb_frames']) < 2:
        raise ValueError('empty/short source')
    return {'codec': v['codec_name'], 'profile': v.get('profile'), 'bit_rate': int(v.get('bit_rate', 0)), 'width': int(v['width']), 'height': int(v['height']), 'fps': float(fps),
            'num_frames': int(v['nb_frames']), 'fps_rational': str(fps),
            'time_base': v['time_base'], 'start_pts': int(v['start_pts']), 'duration': float(v['duration'])}


def decoded_frames(path, neutralize=False):
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1',
               '-i', str(path), '-map', '0:v:0', '-an', '-filter_threads', '1']
    if neutralize:
        command += ['-vf', 'lutyuv=y=val:u=128:v=128']
    command += ['-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p', '-threads', '1',
                '-f', 'framemd5', '-']
    lines = run(command).decode().splitlines()
    return [line.strip() for line in lines if line and not line.startswith('#')]


def quality(source, encoded, neutralize=False):
    # Compare all decoded frames in native FFmpeg; compression is explicit, not pixel-exact.
    expected = '[0:v]lutyuv=y=val:u=128:v=128[e];' if neutralize else '[0:v]null[e];'
    graph = expected + '[e]split[a][b];[1:v]split[c][d];[a][c]psnr[p];[b][d]ssim[s]'
    result = subprocess.run(['ffmpeg', '-nostdin', '-v', 'info', '-threads', '1', '-i', str(source),
        '-threads', '1', '-i', str(encoded), '-filter_complex_threads', '1', '-filter_complex', graph,
        '-map', '[p]', '-map', '[s]', '-an', '-threads', '1', '-f', 'null', '-'], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])
    psnr = min(99.0, float(re.findall(r'average:([0-9.inf]+)', result.stderr)[-1]))
    ssim = float(re.findall(r'All:([0-9.]+)', result.stderr)[-1])
    if psnr < 35 or ssim < .95:
        raise ValueError(f'Compression quality below admission threshold: PSNR={psnr}, SSIM={ssim}')
    return {'psnr_db': psnr, 'ssim': ssim}


def packet_timing(path):
    packets = json.loads(run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                              '-show_packets', '-show_entries', 'packet=pts,duration',
                              '-of', 'json', str(path)]))['packets']
    return sorted((int(p['pts']), int(p['duration'])) for p in packets)


def check_resume(directory, row, commit):
    validate_sample_directory(directory, expected_commit=commit)
    m = json.loads((directory/'metadata.json').read_text())
    identity = {k: row[k] for k in ['bucket', 'key', 'version_id', 'sha256', 'size']}
    if m['optional']['source_object'] != identity:
        raise ValueError('resume source identity conflict')
    for name, expected in m['optional']['payload_sha256'].items():
        if sha(directory/name) != expected:
            raise ValueError(f'resume payload conflict: {name}')
    return m


def generate(row, source, output, commit, preset='veryfast'):
    sid = f'{TASK_ID}_{TASK_NAME}_{row["index"]:09d}'
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    destination = output/sid
    if destination.exists():
        m = check_resume(destination, row, commit)
        return {'sample_id': sid, 'path': str(destination), 'resumed': True, 'metadata': m}
    source = Path(source)
    if source.stat().st_size != row['size'] or sha(source) != row['sha256']:
        raise ValueError('Raw size/SHA-256 mismatch')
    props = probe(source)
    source_codec = props.pop('codec')
    source_profile = props.pop('profile')
    source_bitrate = props.pop('bit_rate')
    copy_target = source_codec == 'h264' and source_profile in {'Constrained Baseline', 'Baseline', 'Main', 'High'} and 0 < source_bitrate <= 8_000_000
    with tempfile.TemporaryDirectory(prefix=f'.{sid}-', dir=output) as scratch:
        stage = Path(scratch)/sid
        (stage/'reference').mkdir(parents=True)
        # Keep compatible Target bytes; incompatible codecs share the Input decode.
        if copy_target:
            shutil.copyfile(source, stage/'target_video.mp4')
        graph = ('[0:v:0]split=2[g][r]' if copy_target else '[0:v:0]split=3[g][r][target]')
        graph += ';[g]lutyuv=y=val:u=128:v=128[gray];[r]select=eq(n\\,0)[ref]'
        encode = ['-an', '-c:v', 'libx264', '-preset', preset, '-crf', '18', '-profile:v', 'high', '-maxrate', '8M', '-bufsize', '8M', '-bf', '0',
             '-pix_fmt', 'yuv420p', '-threads', '1', '-fps_mode', 'passthrough',
             '-video_track_timescale', str(Fraction(props['time_base']).denominator),
             '-movie_timescale', str(Fraction(props['time_base']).denominator),
             '-output_ts_offset', f"{float(props['start_pts']*Fraction(props['time_base'])):.12f}",
             '-map_metadata', '-1', '-movflags', '+faststart']
        command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1',
             '-i', str(source), '-filter_complex_threads', '1', '-filter_complex', graph,
             '-map', '[gray]', *encode, str(stage/'input_video.mp4'),
             '-map', '[ref]', '-frames:v', '1', '-c:v', 'png', '-pix_fmt', 'rgb24',
             '-threads', '1', '-update', '1', str(stage/'reference/first_frame.png')]
        if not copy_target:
            command += ['-map', '[target]', *encode, str(stage/'target_video.mp4')]
        run(command)
        generated = probe(stage/'input_video.mp4')
        generated.pop('bit_rate')
        if generated.pop('profile') != 'High' or generated.pop('codec') != 'h264':
            raise ValueError('Input codec is not H.264')
        if generated != props:
            raise ValueError(f'Input media identity drift: {props} vs {generated}')
        if packet_timing(source) != packet_timing(stage/'input_video.mp4'):
            raise ValueError('absolute frame timestamp or packet duration drift')
        input_frames = decoded_frames(stage/'input_video.mp4')
        if input_frames != decoded_frames(stage/'input_video.mp4', neutralize=True) or len(input_frames) != props['num_frames']:
            raise ValueError('neutral chroma or frame count audit failed')
        input_quality = quality(source, stage/'input_video.mp4', neutralize=True)
        original_rgb = run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(source),
                            '-frames:v', '1', '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
        from PIL import Image
        if Image.open(stage/'reference/first_frame.png').convert('RGB').tobytes() != original_rgb:
            raise ValueError('Reference differs from Target frame zero')
        target = stage/'target_video.mp4'
        target_props = probe(target)
        target_props.pop('bit_rate')
        target_profile = target_props.pop('profile')
        if target_profile not in {'Constrained Baseline', 'Baseline', 'Main', 'High'} or target_props.pop('codec') != 'h264' or target_props != props:
            raise ValueError('Target codec or media identity drift')
        if copy_target:
            if sha(target) != row['sha256']:
                raise ValueError('Copied Target changed')
        if packet_timing(source) != packet_timing(target):
            raise ValueError('Target timing changed')
        target_quality = {'psnr_db': 99.0, 'ssim': 1.0} if copy_target else quality(source, target)
        (stage/'prompt.txt').write_text(PROMPT, encoding='utf-8')
        ref = stage/'reference/first_frame.png'
        media = {k: props[k] for k in ['width', 'height', 'fps', 'num_frames']}
        hashes = {name: sha(stage/name) for name in ['input_video.mp4', 'target_video.mp4', 'prompt.txt']}
        m = {'schema_version': '1.0', 'sample_id': sid,
             'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'rv2v'},
             'source': {'dataset': 'OpenVid-1M', 'split': row['split'], 'sample_id': row['video'],
                        'uri': f's3://{row["bucket"]}/{row["key"]}'},
             'media': {role: {'file': f'{role}_video.mp4', **media} for role in ['input', 'target']},
             'reference': {'directory': 'reference', 'assets': [
                 {'path': 'reference/first_frame.png', 'mime_type': 'image/png', 'bytes': ref.stat().st_size,
                  'sha256': sha(ref), 'properties': {'width': props['width'], 'height': props['height']}}]},
             'pipeline': {'name': TASK_NAME, 'version': VERSION, 'commit': commit},
             'optional': {'source_object': {k: row[k] for k in ['bucket', 'key', 'version_id', 'sha256', 'size']},
                          'upstream_revision': row['upstream_revision'],
                          'transform': 'source Y with U=V=128 before H.264 High CRF18 VBV8M compression',
                          'preset': preset, 'reference_frame': 0, 'evaluation_start_frame': 1,
                          'source_codec': source_codec,
                          'target_encoding': 'original-h264-copy' if copy_target else 'h264-high-crf18-vbv8m-shared-decode',
                          'fps_rational': props['fps_rational'], 'time_base': props['time_base'],
                          'start_pts': props['start_pts'],
                          'payload_sha256': hashes,
                          'compression_quality': {'input': input_quality, 'target': target_quality},
                          'audit': {'complete_frame_timing': True, 'neutral_input_chroma': True, 'original_target_bytes': copy_target,
                                    'compression_quality_pass': True, 'browser_codec_h264': True,
                                    'reference_rgb_exact': True, 'no_caption_color_leakage': True}},
             'identity': {'sample_fingerprint': ''}}
        m['identity']['sample_fingerprint'] = compute_sample_fingerprint(m)
        (stage/'metadata.json').write_text(json.dumps(m, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        validate_sample_directory(stage, expected_commit=commit)
        # An existing destination is never replaced, including concurrent runs.
        os.rename(stage, destination)
    return {'sample_id': sid, 'path': str(destination), 'resumed': False, 'metadata': m}
