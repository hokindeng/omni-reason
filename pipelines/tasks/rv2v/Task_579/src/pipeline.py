"""Complete natural RGB segments -> publisher object-mask overlays.

No model inference. NPZ is safely streamed to mmap; future masks never enter Reference.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile
from fractions import Fraction

import numpy as np
from PIL import Image
from core.base import compute_sample_fingerprint, validate_sample_directory

TASK_ID = 'Task_579'
TASK_NAME = 'rgb_with_first_frame_object_reference_to_publisher_mask_overlay'
REVISION = '04365cc49f9b03211ade1a2fc83309a2b7fe9907'
PROMPT = ('Using the highlighted object in the reference image, overlay its visible region in every frame '
          'of the input video with a semi-transparent magenta mask. Preserve the original RGB scene, '
          'timing and frame order.\n')
COLOR = np.array([255, 0, 255], dtype=np.float32)
ALPHA = 0.45


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def record_digest(record):
    keys = ['mother_id','candidate_output_ordinal','source_url','source_revision',
            'raw_member_suffix','mask_member_suffix','ranked_annotations']
    identity = {key: record[key] for key in keys if key in record}
    return hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def probe(path):
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
               '-show_entries', 'stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,duration:frame=best_effort_timestamp_time',
               '-show_frames', '-of', 'json', str(path)]
    data = json.loads(subprocess.check_output(command))
    stream = data['streams'][0]
    pts = [float(f['best_effort_timestamp_time']) for f in data['frames']]
    if len(pts) != int(stream['nb_read_frames']) or not pts:
        raise ValueError('Incomplete true-frame/PTS probe')
    return stream, pts


def extract_mask(npz_path, destination, max_bytes=80 * 1024**3):
    with zipfile.ZipFile(npz_path) as archive:
        if archive.namelist() != ['arr_0.npy']:
            raise ValueError('NPZ must contain exactly arr_0.npy')
        entry = archive.getinfo('arr_0.npy')
        if entry.file_size > max_bytes:
            raise ValueError('Decoded mask exceeds bounded scratch capacity')
        if shutil.disk_usage(destination.parent).free < entry.file_size + 2 * 1024**3:
            raise ValueError('Insufficient bounded scratch space')
        with archive.open(entry) as source, destination.open('xb') as target:
            shutil.copyfileobj(source, target, length=4 * 1024**2)
    mask = np.load(destination, mmap_mode='r', allow_pickle=False)
    if mask.ndim != 3 or mask.dtype.kind not in 'ui' or not mask.flags.c_contiguous:
        raise ValueError('Mask must be contiguous integer TxHxW labels')
    return mask


def overlay(rgb, binary):
    if rgb.dtype != np.uint8 or binary.shape != rgb.shape[:2]:
        raise ValueError('RGB/mask shape or dtype mismatch')
    result = rgb.copy()
    result[binary] = np.rint((1 - ALPHA) * rgb[binary].astype(np.float32) + ALPHA * COLOR).astype(np.uint8)
    return result


def validate_task_sample(directory, expected_commit=None):
    directory = Path(directory)
    validate_sample_directory(directory, expected_commit=expected_commit)
    m = json.loads((directory / 'metadata.json').read_text())
    if (directory / 'prompt.txt').read_text() != PROMPT:
        raise ValueError('Prompt drift')
    for name, digest in m['optional']['payload_sha256'].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f'Payload changed: {name}')
    if m['optional']['source_revision'] != REVISION or m['optional']['render'] != {'rgb': [255, 0, 255], 'alpha': ALPHA}:
        raise ValueError('Source/render contract drift')
    if m['media']['input']['num_frames'] != m['media']['target']['num_frames']:
        raise ValueError('Output timelines differ')
    return m


def read_exact(stream, size):
    blocks = []
    remaining = size
    while remaining:
        block = stream.read(remaining)
        if not block:
            raise ValueError('Decoded RGB ended before expected segment')
        blocks.append(block)
        remaining -= len(block)
    return b''.join(blocks)


def generate_one(record, source_dir, output_root, scratch_root, commit, source_uri, raw_receipt=None):
    began = time.monotonic()
    deadline = float(os.environ.get('TASK579_DEADLINE_EPOCH', 'inf'))
    if time.time() >= deadline:
        raise ValueError('Generation deadline reached')
    mother = record['mother_id']
    ordinal = record['candidate_output_ordinal']
    sample_id = f'{TASK_ID}_{TASK_NAME}_{ordinal:09d}'
    source_dir, output_root, scratch_root = map(Path, (source_dir, output_root, scratch_root))
    raw, packed = source_dir / f'{mother}.0.mp4', source_dir / 'all_masks.npz'
    if not source_uri.startswith('s3://'):
        raise ValueError('Formal source URI must identify retained Raw S3')
    raw_hash, mask_hash = sha256_file(raw), sha256_file(packed)
    retained_raw = {role: {key: item[key] for key in ['uri', 'version_id', 'sha256', 'bytes']}
                    for role, item in (raw_receipt or {}).items() if role in ['rgb', 'mask']}
    output_root.mkdir(parents=True, exist_ok=True)
    scratch_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / sample_id
    if destination.exists():
        metadata = validate_task_sample(destination, commit)
        if metadata['optional']['source_sha256'] != {'rgb': raw_hash, 'mask_npz': mask_hash}:
            raise ValueError('Existing output source differs')
        if metadata['source']['uri'] != source_uri or metadata['optional']['retained_raw'] != retained_raw:
            raise ValueError('Existing output retained Raw identity differs')
        if metadata['optional']['mother_record_sha256'] != record_digest(record):
            raise ValueError('Existing output candidate contract differs')
        return {'sample_id': sample_id, 'status': 'verified-existing', 'seconds': time.monotonic() - began}
    stream, pts = probe(raw)
    width, height = int(stream['width']), int(stream['height'])
    fps_fraction = Fraction(stream['avg_frame_rate'])
    fps = float(fps_fraction)
    if width % 2 or height % 2:
        raise ValueError('Odd source dimensions require a reviewed encoding choice')
    with tempfile.TemporaryDirectory(prefix=mother + '-', dir=scratch_root) as temporary:
        temp = Path(temporary)
        masks = extract_mask(packed, temp / 'mask.npy')
        if masks.shape != (len(pts), height, width):
            raise ValueError(f'Mask/RGB mismatch {masks.shape} vs {(len(pts), height, width)}')
        rejected = []
        chosen = None
        for annotation in record['ranked_annotations']:
            start, end, mask_id = (annotation[k] for k in ['start_frame', 'end_frame_exclusive', 'mask_id'])
            if not (0 <= start < end <= len(pts)):
                rejected.append({'annotation': annotation, 'reason': 'out_of_bounds'})
                continue
            count = end - start
            if count < 20 or count / fps < 1:
                rejected.append({'annotation': annotation, 'reason': 'too_short'})
                continue
            deltas = np.diff(pts[start:end])
            if not np.allclose(deltas, 1 / fps, atol=2e-5, rtol=1e-3):
                rejected.append({'annotation': annotation, 'reason': 'nonuniform_pts_needs_alignment'})
                continue
            areas = [int(np.count_nonzero(masks[i] == mask_id)) for i in range(start, end)]
            present = [i for i, area in enumerate(areas) if area]
            if not present:
                rejected.append({'annotation': annotation, 'reason': 'object_all_empty'})
                continue
            chosen = (annotation, areas, present[0])
            break
        if chosen is None:
            raise ValueError('No valid natural segment: ' + json.dumps(rejected))
        annotation, areas, first_visible = chosen
        start, end, mask_id = (annotation[k] for k in ['start_frame', 'end_frame_exclusive', 'mask_id'])
        count = end - start
        sample = temp / sample_id
        (sample / 'reference').mkdir(parents=True)
        reader_command = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(raw), '-vf',
                          f'select=between(n\\,{start}\\,{end-1})', '-fps_mode', 'passthrough',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1']
        writers = []
        logs = []
        reader = None
        try:
            reader_log = (temp / 'decode.log').open('wb'); logs.append(reader_log)
            reader = subprocess.Popen(reader_command, stdout=subprocess.PIPE, stderr=reader_log)
            for role in ['input', 'target']:
                log = (temp / f'{role}.log').open('wb'); logs.append(log)
                command = ['ffmpeg', '-nostdin', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{width}x{height}', '-r', str(fps_fraction), '-i', 'pipe:0',
                           '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-threads', '2',
                           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(sample / f'{role}_video.mp4')]
                writers.append(subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log))
            for offset in range(count):
                if time.time() >= deadline:
                    raise ValueError('Generation deadline reached')
                rgb = np.frombuffer(read_exact(reader.stdout, width * height * 3), dtype=np.uint8).reshape(height, width, 3)
                target = overlay(rgb, masks[start + offset] == mask_id)
                writers[0].stdin.write(rgb.tobytes()); writers[1].stdin.write(target.tobytes())
                if offset == first_visible:
                    Image.fromarray(target).save(sample / 'reference/object.png')
            if reader.stdout.read(1):
                raise ValueError('Decoded RGB exceeds selected segment')
            for writer in writers:
                writer.stdin.close()
            if reader.wait() != 0 or any(writer.wait() != 0 for writer in writers):
                raise ValueError('ffmpeg decode/encode failure')
        finally:
            for process in [reader, *writers]:
                if process is not None and process.poll() is None:
                    process.kill(); process.wait()
                if process is not None:
                    if process.stdout is not None:
                        process.stdout.close()
                    if process.stdin is not None and not process.stdin.closed:
                        process.stdin.close()
            for log in logs:
                log.close()
        (sample / 'prompt.txt').write_text(PROMPT)
        media = {}
        for role in ['input', 'target']:
            actual, actual_pts = probe(sample / f'{role}_video.mp4')
            if int(actual['nb_read_frames']) != count or len(actual_pts) != count or abs(float(Fraction(actual['avg_frame_rate'])) - fps) > 1e-6:
                raise ValueError('Encoded timing/frame mismatch')
            media[role] = {'file': f'{role}_video.mp4', 'width': width, 'height': height, 'fps': fps, 'num_frames': count}
        ref = sample / 'reference/object.png'
        metadata = {
            'schema_version': '1.0', 'sample_id': sample_id,
            'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'rv2v'},
            'source': {'dataset': 'TencentARC/VPData-Videvo', 'split': 'train', 'sample_id': mother, 'uri': source_uri},
            'media': media,
            'reference': {'directory': 'reference', 'assets': [{'path': 'reference/object.png', 'mime_type': 'image/png',
                          'bytes': ref.stat().st_size, 'sha256': sha256_file(ref), 'properties': {'width': width, 'height': height}}]},
            'pipeline': {'name': TASK_NAME, 'version': '1.0.0', 'commit': commit},
            'optional': {'source_revision': REVISION, 'source_url': record['source_url'], 'annotation': annotation,
                         'annotation_interval': '[start_frame,end_frame)', 'source_fps_rational': str(fps_fraction),
                         'source_frame_count': len(pts), 'source_sha256': {'rgb': raw_hash, 'mask_npz': mask_hash},
                         'retained_raw': retained_raw,
                         'mother_record_sha256': record_digest(record),
                         'reference_source_frame': start + first_visible, 'reference_segment_time_seconds': first_visible / fps,
                         'reference_policy': 'First nonempty target mask; exactly one source frame; no future trajectory/masks.',
                         'render': {'rgb': [255, 0, 255], 'alpha': ALPHA}, 'publisher_automatic_pseudolabel': True,
                         'source_rights': 'Publisher/source records retained; Owner explicitly confirmed proceeding on disclosed basis. No third-party grant asserted.',
                         'mask_area_fraction': {'min': min(areas)/(width*height), 'mean': sum(areas)/(count*width*height), 'max': max(areas)/(width*height)},
                         'empty_mask_frames': sum(x == 0 for x in areas), 'rejected_annotations': rejected,
                         'payload_sha256': {name: sha256_file(sample / name) for name in ['input_video.mp4','target_video.mp4','prompt.txt']}},
        }
        metadata['identity'] = {'sample_fingerprint': compute_sample_fingerprint(metadata)}
        (sample / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
        validate_task_sample(sample, commit)
        # Same filesystem rename; exclusive destination checked again. Formal runner holds a single writer lock.
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(sample, destination)
    return {'sample_id': sample_id, 'status': 'created', 'num_frames': count, 'fps': fps,
            'seconds': time.monotonic() - began, 'mask_area_fraction': metadata['optional']['mask_area_fraction']}
