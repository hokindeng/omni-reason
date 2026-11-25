#!/usr/bin/env python3
"""Independently audit decoded media against publisher bytes via protobuf's parser."""
from pathlib import Path
import argparse
import gzip
import hashlib
import io
import json
import struct
import subprocess
import sys

import boto3
import crc32c
import numpy as np
from PIL import Image, ImageDraw
from tfrecord import example_pb2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.base import validate_metadata


def check_crc(data, expected):
    value = crc32c.crc32c(data)
    masked = (((value >> 15) | (value << 17)) + 0xa282ead8) & 0xffffffff
    if masked != struct.unpack('<I', expected)[0]:
        raise ValueError('Independent TFRecord CRC mismatch')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--contacts-dir', type=Path)
    parser.add_argument('--ffprobe', default='ffprobe')
    args = parser.parse_args()
    config = json.loads((ROOT / 'config.json').read_text())
    s3 = boto3.client('s3', region_name='us-east-2')
    spec = config['inventory']
    bucket, key = spec['uri'][5:].split('/', 1)
    packed = s3.get_object(Bucket=bucket, Key=key, VersionId=spec['version_id'])['Body'].read()
    if hashlib.sha256(packed).hexdigest() != spec['sha256']:
        raise ValueError('Frozen inventory differs')
    inventory = json.loads(gzip.decompress(packed))
    rows = {row['sample_id']: row for row in inventory['eligible']}
    results = []
    for folder in sorted(args.samples.iterdir()):
        if not folder.is_dir() or folder.name not in rows:
            raise ValueError('Unexpected sample directory')
        if {path.name for path in folder.iterdir()} != {'input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json'}:
            raise ValueError('Exactly-four-file contract failed')
        row = rows[folder.name]
        raw = config['raw_objects'][row['object']]
        bucket, key = raw['uri'][5:].split('/', 1)
        start, size = row['offset'], row['payload_bytes']
        data = s3.get_object(Bucket=bucket, Key=key, VersionId=raw['version_id'], Range=f'bytes={start}-{start + size + 15}')['Body'].read()
        if len(data) != size + 16 or struct.unpack('<Q', data[:8])[0] != size:
            raise ValueError('Independent record framing mismatch')
        check_crc(data[:8], data[8:12])
        check_crc(data[12:-4], data[-4:])
        if hashlib.sha256(data[12:-4]).hexdigest() != row['record_sha256']:
            raise ValueError('Independent record fingerprint mismatch')
        example = example_pb2.Example()
        example.ParseFromString(data[12:-4])
        features = example.features.feature
        if set(features) != {'image', 'x', 'dx_dt'}:
            raise ValueError('Source features differ')
        with Image.open(io.BytesIO(features['image'].bytes_list.value[0])) as image:
            if image.mode != 'RGB' or image.size != (32, 8192):
                raise ValueError('Independent source image shape mismatch')
            frames = np.asarray(image).reshape(256, 32, 32, 3)
        if hashlib.sha256(frames.tobytes()).hexdigest() != row['image_sha256']:
            raise ValueError('Independent RGB interpretation mismatch')
        for name in ('x', 'dx_dt'):
            state = np.array(features[name].int64_list.value, dtype='<i8').view('<f8').reshape(256, 6)
            if not np.isfinite(state).all():
                raise ValueError('Nonfinite auxiliary state')
            if name == 'x' and hashlib.sha256(state.tobytes()).hexdigest() != row['camera_sha256']:
                raise ValueError('Independent state interpretation mismatch')
        metadata = json.loads((folder / 'metadata.json').read_text())
        validate_metadata(metadata, sample_id=folder.name, expected_commit=args.commit, require_1_2=True)
        variant, split_file = row['object'].split('/')[1:]
        split = split_file.removesuffix('.tfrecord')
        expected_source = {'dataset': 'DM Hamiltonian Dynamics Suite / MuJoCo Room', 'split': split,
                           'sample_id': f'{variant}/{split}/{row["record_index"]:06d}', 'uri': raw['uri']}
        expected_optional = {'trajectory': variant, 'record_index': row['record_index'],
                             'record_sha256': row['record_sha256'], 'trajectory_rgb_sha256': row['image_sha256'],
                             'initial_frame_group': row['first_frame_sha256'], 'source_version_id': raw['version_id']}
        if metadata['source'] != expected_source or metadata['optional'] != expected_optional:
            raise ValueError('Metadata/source disagreement')
        if metadata['task'] != {'id': 'Task_495', 'name': config['task_name'], 'modality': 'v2v'} or metadata['pipeline']['version'] != config['version']:
            raise ValueError('Metadata task/recipe disagreement')
        if (folder / 'prompt.txt').read_bytes() != config['prompt'].encode():
            raise ValueError('Exact prompt disagreement')
        result = {'sample_id': folder.name, 'record_sha256': row['record_sha256'], 'source_crc': 'PASS'}
        contact = Image.new('RGB', (18 * 64, 9 * 80)) if args.contacts_dir else None
        for role, lower, upper in [('input', 0, 81), ('target', 81, 162)]:
            path = folder / (role + '_video.mp4')
            declared = metadata['media'][role]
            if declared != {'file': role + '_video.mp4', 'width': 64, 'height': 64, 'fps': 10.0, 'num_frames': 81}:
                raise ValueError('Declared media differs from continuation contract')
            probe = json.loads(subprocess.check_output([args.ffprobe, '-v', 'error', '-show_streams', '-count_frames', '-of', 'json', str(path)]))
            if len(probe['streams']) != 1:
                raise ValueError('Unexpected additional stream')
            stream = probe['streams'][0]
            if (stream['codec_name'], stream['width'], stream['height'], stream.get('pix_fmt'), stream['avg_frame_rate'], int(stream['nb_read_frames'])) != ('h264', 64, 64, 'yuv420p', '10/1', 81):
                raise ValueError('Independent stream properties disagree')
            decoded = subprocess.check_output([args.ffmpeg, '-v', 'error', '-threads', '1', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', '-'])
            if len(decoded) != 81 * 64 * 64 * 3:
                raise ValueError('Independent full decode/frame-count mismatch')
            observed = np.frombuffer(decoded, np.uint8).reshape(81, 64, 64, 3)
            if contact is not None:
                draw = ImageDraw.Draw(contact)
                for index, frame in enumerate(observed):
                    ordinal = lower + index
                    x, y = ordinal % 18 * 64, ordinal // 18 * 80
                    contact.paste(Image.fromarray(frame), (x, y))
                    draw.text((x + 2, y + 65), str(ordinal), fill='white')
            expected = np.stack([np.asarray(Image.fromarray(frame).resize((64, 64), Image.Resampling.NEAREST)) for frame in frames[lower:upper]])
            errors = np.abs(observed.astype(float) - expected).mean((1, 2, 3))
            if errors.mean() > 3 or errors.max() > 5:
                raise ValueError('Independent source-window/decoded-media disagreement')
            result[role] = {'frames': 81, 'source_interval': [lower, upper], 'mean_rgb_mae': float(errors.mean()),
                            'max_frame_rgb_mae': float(errors.max()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        if contact is not None:
            args.contacts_dir.mkdir(parents=True, exist_ok=True)
            contact.save(args.contacts_dir / (folder.name + '.png'))
        results.append(result)
    if not results:
        raise ValueError('Empty audit')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({'status': 'PASS', 'sample_count': len(results), 'decoded_frames': 162 * len(results),
                                     'independent_parser': 'tfrecord/protobuf', 'samples': results}, indent=2) + '\n')
    print(json.dumps({'status': 'PASS', 'sample_count': len(results)}))


if __name__ == '__main__':
    main()
