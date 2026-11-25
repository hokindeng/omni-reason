"""Strict reader for the retained publisher TFRecord/PNG representation."""
from __future__ import annotations

import hashlib
import io
import struct

import google_crc32c
import numpy as np
from PIL import Image


def varint(data, pos):
    value = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
        shift += 7
        if shift > 70:
            raise ValueError('Invalid protobuf varint')


def fields(data):
    pos = 0
    while pos < len(data):
        tag, pos = varint(data, pos)
        wire, key = tag & 7, tag >> 3
        if wire == 2:
            size, pos = varint(data, pos)
            value = data[pos:pos + size]
            pos += size
            if len(value) != size:
                raise ValueError('Truncated protobuf')
        elif wire == 0:
            value, pos = varint(data, pos)
        else:
            raise ValueError('Unsupported protobuf wire')
        yield key, value


def parse_example(data):
    entries = fields(next(value for key, value in fields(data) if key == 1))
    result = {}
    for _, entry in entries:
        mapping = dict(fields(entry))
        name = mapping[1].decode()
        kind, payload = next(fields(mapping[2]))
        value = next(fields(payload))[1]
        if name in result:
            raise ValueError('Duplicate feature')
        if kind == 1:
            result[name] = value
        elif kind == 3:
            values = []
            pos = 0
            while pos < len(value):
                number, pos = varint(value, pos)
                values.append(number)
            result[name] = np.asarray(values, dtype='<u8').view('<f8').reshape(256, 6)
        else:
            raise ValueError('Unexpected feature type')
    if set(result) != {'image', 'x', 'dx_dt'}:
        raise ValueError('Feature drift')
    image = Image.open(io.BytesIO(result.pop('image')))
    if image.mode != 'RGB' or image.size != (32, 8192):
        raise ValueError('Publisher PNG shape/mode drift')
    result['image'] = np.asarray(image).reshape(256, 32, 32, 3)
    return result


def masked_crc(data):
    crc = google_crc32c.value(data)
    return (((crc >> 15) | (crc << 17)) + 0xa282ead8) & 0xffffffff


def read_record(stream, row):
    stream.seek(row['offset'])
    header = stream.read(12)
    if len(header) != 12 or masked_crc(header[:8]) != struct.unpack('<I', header[8:])[0]:
        raise ValueError('TFRecord header CRC mismatch')
    size = struct.unpack('<Q', header[:8])[0]
    if size != row['payload_bytes'] or size > 5_000_000:
        raise ValueError('Record length differs from frozen inventory')
    payload, tail = stream.read(size), stream.read(4)
    if len(payload) != size or len(tail) != 4 or masked_crc(payload) != struct.unpack('<I', tail)[0]:
        raise ValueError('TFRecord payload CRC mismatch')
    if hashlib.sha256(payload).hexdigest() != row['record_sha256']:
        raise ValueError('Record digest differs from frozen inventory')
    return parse_example(payload)


def inspect_example(example):
    """Same numeric QC recipe as the whole-source preflight, without media creation."""
    image, camera, derivative = example['image'], example['x'], example['dx_dt']
    reasons = []
    if not np.isfinite(camera).all() or not np.isfinite(derivative).all():
        reasons.append('nonfinite_camera')
    elif not np.array_equal(camera[:, 3:], derivative[:, :3]):
        reasons.append('velocity_pairing_mismatch')
    signed = image.astype(np.int16)
    differences = np.abs(np.diff(signed[:162], axis=0)).mean((1, 2, 3))
    motion = [float(np.median(differences[:80])), float(np.median(differences[81:]))]
    contrast = [float(np.median(np.std(image[start:stop].astype(float), (1, 2, 3))))
                for start, stop in [(0, 81), (81, 162)]]
    spatial = float(np.mean(np.abs(np.diff(signed[:162], axis=2))))
    if min(motion) < 0.25:
        reasons.append('low_visible_motion')
    if min(contrast) < 5 or spatial < 1:
        reasons.append('low_structure_or_occluded')
    return {
        'reasons': reasons,
        'image_sha256': hashlib.sha256(image.tobytes()).hexdigest(),
        'first_frame_sha256': hashlib.sha256(image[0].tobytes()).hexdigest(),
        'camera_sha256': hashlib.sha256(camera.tobytes()).hexdigest(),
        'frame_count': 256,
        'motion_median': motion,
        'contrast_median': contrast,
        'spatial_mae': spatial,
        'boundary_mae': float(differences[80]),
        'boundary_to_typical_ratio': float(differences[80] / max(float(np.median(differences)), 1e-9)),
        'camera_position_abs_max': float(np.abs(camera[:, :3]).max()),
        'camera_step_median': float(np.median(np.linalg.norm(np.diff(camera[:, :3], axis=0), axis=1))),
    }


def read_versioned_record(s3, spec, row):
    """Selected-record optimization after whole-source retention/census is frozen."""
    bucket, key = spec['uri'][5:].split('/', 1)
    start = row['offset']
    end = start + row['payload_bytes'] + 15
    if start < 0 or end >= spec['bytes']:
        raise ValueError('Selected record exceeds frozen source')
    response = s3.get_object(Bucket=bucket, Key=key, VersionId=spec['version_id'], Range=f'bytes={start}-{end}')
    with response['Body'] as stream:
        data = stream.read()
    if response.get('VersionId') != spec['version_id'] or len(data) != row['payload_bytes'] + 16:
        raise ValueError('Selected exact-version range mismatch')
    # CRC framing and the frozen record SHA bind the range to the complete census.
    return read_record(io.BytesIO(data), dict(row, offset=0))
