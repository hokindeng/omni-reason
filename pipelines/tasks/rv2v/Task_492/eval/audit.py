#!/usr/bin/env python3
"""Audit real five-part outputs, decoded media, source pairing and encoding fidelity."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
import numpy as np
from PIL import Image
from core.base import validate_metadata, validate_metadata_set, validate_sample_directory
from core.git import resolve_clean_commit
from pipeline.config import WIDTH, HEIGHT, FRAME_COUNT, FPS, PROMPT, REFERENCE_PATH
from pipeline.pipeline import FILES, inspect_existing, metadata_for, runtime
from pipeline.render import draw_tracks, reference_bytes
from pipeline.source import Source
from pipeline.tracks import annotation_arrays, visible_window, query_candidate
from pipeline.util import sha256, write_json_new


def decode(ffmpeg, path):
    process = subprocess.Popen([str(ffmpeg), '-v', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    size = WIDTH * HEIGHT * 3
    try:
        while True:
            block = bytearray()
            while len(block) < size:
                chunk = process.stdout.read(size - len(block))
                if not chunk:
                    break
                block.extend(chunk)
            if not block:
                break
            if len(block) != size:
                raise ValueError('truncated decoded frame')
            yield np.frombuffer(block, np.uint8).reshape(HEIGHT, WIDTH, 3).copy()
        error = process.stderr.read().decode(errors='replace')
        if process.wait() != 0:
            raise ValueError('media decode failed: ' + error)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
        process.stderr.close()


def psnr(expected, decoded):
    error = np.mean((np.asarray(expected).astype(np.float32) - decoded.astype(np.float32)) ** 2)
    return 100.0 if error == 0 else float(10 * math.log10(255 ** 2 / error))


def format_reference(ffmpeg, frames, path):
    """Lossless reference after the contract-mandated BT.709/yuv420 conversion."""
    process = subprocess.Popen([str(ffmpeg), '-v', 'error', '-nostdin', '-n',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s:v', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', 'pipe:0',
        '-an', '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709',
        '-c:v', 'ffv1', '-level', '3', '-threads', '1', '-pix_fmt', 'yuv420p',
        '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
        str(path)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(frame)
        process.stdin.close()
        error = process.stderr.read().decode(errors='replace')
        if process.wait() != 0:
            raise ValueError('lossless format reference failed: ' + error)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stderr.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audit-dir', type=Path, required=True)
    p.add_argument('--source-cache', type=Path, required=True)
    p.add_argument('--archive-root', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--ffmpeg', type=Path, default=Path('/opt/task492-tools/ffmpeg'))
    p.add_argument('--ffprobe', type=Path, default=Path('/opt/task492-tools/ffprobe'))
    args = p.parse_args()
    commit = resolve_clean_commit(ROOT.parents[2])
    runtime(args.ffmpeg, args.ffprobe)
    source = Source(args.source_cache, args.archive_root)
    catalog = {c['sample_id']: c for c in source.catalog}
    directories = sorted(args.output.iterdir())
    if any(not d.is_dir() or d.name not in catalog for d in directories) or not directories:
        raise ValueError('unknown or non-sample payload entry')
    results = []
    fingerprints = set()
    for directory in directories:
        candidate = catalog[directory.name]
        split, sequence = candidate['split'], candidate['sequence']
        sequence_root = source.cached_sequence(split, sequence)
        if sequence_root is None:
            raise ValueError('audit needs verified source sequence cache; rerun bounded source acquisition')
        index = source.indices[split][sequence]
        size = index['sizes'][0]
        with annotation_arrays(sequence_root / index['annotation'][0]['member'], args.source_cache / 'audit-arrays' / uuid.uuid4().hex, include_motion=True) as data:
            candidate = query_candidate(data, candidate, size)
            reference = reference_bytes(sequence_root / index['rgb'][str(candidate['start'])], candidate, size)
            metadata = metadata_for(source, candidate, commit, reference)
            receipt = inspect_existing(directory, args.audit_dir / 'samples' / (directory.name + '.json'), metadata, args.ffprobe)
            if (directory / REFERENCE_PATH).read_bytes() != reference:
                raise ValueError('reference is not the exact query-marked first frame')
            fingerprint = metadata['identity']['sample_fingerprint']
            if fingerprint in fingerprints:
                raise ValueError('duplicate logical sample fingerprint')
            fingerprints.add(fingerprint)
            xy, mask = visible_window(data, candidate['start'], *size)
            if mask[:, candidate['selected_publisher_ids']].sum(axis=0).tolist() != candidate['visible_counts']:
                raise ValueError('publisher visibility counts do not reproduce')
            xy = np.array(xy[:, candidate['selected_publisher_ids']], dtype=np.float64, copy=True)
            mask = mask[:, candidate['selected_publisher_ids']].copy()
            adjacent = mask[:-1] & mask[1:]
            with np.errstate(invalid='ignore'):
                speed = np.linalg.norm(np.diff(xy, axis=0), axis=2)[adjacent]
            xy[..., 0] *= WIDTH / size[0]
            xy[..., 1] *= HEIGHT / size[1]
            frames = {role: decode(args.ffmpeg, directory / (role + '_video.mp4')) for role in ['input', 'target']}
            hashes = {role: [] for role in frames}
            qualities = {role: [] for role in frames}
            expected_frames = {role: [] for role in frames}
            differences, input_means, input_stdevs = [], [], []
            try:
                for frame in range(FRAME_COUNT):
                    with Image.open(sequence_root / index['rgb'][str(candidate['start'] + frame)]) as raw:
                        expected_input = raw.convert('RGB').resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
                    expected_target = draw_tracks(expected_input, xy, mask, candidate['selected_publisher_ids'], frame)
                    if frame == 0:
                        with Image.open(directory / REFERENCE_PATH) as ref:
                            if ref.convert('RGB').tobytes() != expected_target.tobytes():
                                raise ValueError('Reference/Target initial query pixels differ')
                    decoded = {}
                    for role, expected in [('input', expected_input), ('target', expected_target)]:
                        decoded[role] = next(frames[role])
                        hashes[role].append(hashlib.sha256(decoded[role].tobytes()).hexdigest())
                        qualities[role].append(psnr(expected, decoded[role]))
                        expected_bytes = expected.tobytes()
                        if hashlib.sha256(expected_bytes).hexdigest() != receipt['media'][role]['pre_encoding_rgb_sha256'][frame]:
                            raise ValueError('pre-encoding source/target frame equality failed')
                        expected_frames[role].append(expected_bytes)
                    differences.append(int(np.any(decoded['input'] != decoded['target'], axis=2).sum()))
                    input_means.append(float(decoded['input'].mean()))
                    input_stdevs.append(float(decoded['input'].std()))
                for iterator in frames.values():
                    if next(iterator, None) is not None:
                        raise ValueError('extra decoded video frame')
            finally:
                for iterator in frames.values():
                    iterator.close()
        # The ideal RGB comparison includes unavoidable 4:2:0 chroma loss.
        # Keep it visible, but assess codec distortion against a lossless
        # reference in the mandated output format. At most 112 MB of bounded
        # expected RGB frames are held for one pair.
        codec_qualities = {role: [] for role in expected_frames}
        with tempfile.TemporaryDirectory(prefix='format-reference-', dir=args.audit_dir) as temporary:
            for role, expected in expected_frames.items():
                reference_path = Path(temporary) / (role + '.mkv')
                format_reference(args.ffmpeg, expected, reference_path)
                reference = decode(args.ffmpeg, reference_path)
                actual = decode(args.ffmpeg, directory / (role + '_video.mp4'))
                try:
                    for frame in range(FRAME_COUNT):
                        codec_qualities[role].append(psnr(next(reference), next(actual)))
                    if next(reference, None) is not None or next(actual, None) is not None:
                        raise ValueError('format-reference frame accounting mismatch')
                finally:
                    reference.close()
                    actual.close()
        del expected_frames
        if min(min(values) for values in codec_qualities.values()) < 30:
            raise ValueError('excessive H.264 distortion beyond mandated format conversion')
        if min(input_means) < 1 or min(input_stdevs) < 1:
            raise ValueError('unexpected blank/flat input frame requires investigation')
        result = {'sample_id': directory.name, 'passed': True, 'payload_object_count': len(FILES), 'reference_first_frame_pixel_equality': True, 'scored_frame_start': 1,
                  'producing_commit': commit, 'sample_fingerprint': fingerprint,
                  'pre_encoding_source_and_target_frame_equality': True,
                  'publisher_track_selection_and_visibility_recomputed': True,
                  'decoded_frames': {role: len(h) for role, h in hashes.items()},
                  'unique_decoded_frames': {role: len(set(h)) for role, h in hashes.items()},
                  'decoded_frame_sha256': hashes,
                  'minimum_psnr_db_to_ideal_rgb': {role: min(q) for role, q in qualities.items()},
                  'minimum_h264_psnr_db_to_yuv420_reference': {role: min(q) for role, q in codec_qualities.items()},
                  'h264_psnr_floor_db': 30.0,
                  'format_reference': 'FFV1 lossless yuv420p after the same prescribed BT.709 limited-range conversion',
                  'minimum_input_target_differing_pixels': min(differences),
                  'minimum_input_mean': min(input_means), 'minimum_input_stdev': min(input_stdevs),
                  'median_selected_native_speed_pixels_per_frame': float(np.median(speed)) if len(speed) else 0,
                  'selected_reappearing_tracks': int(((~mask[:-1]) & mask[1:]).any(axis=0).sum()),
                  'selected_visible_fraction': float(mask.mean()), 'minimum_visible_queries': int(mask.sum(axis=1).min()), 'query_quality': candidate['query_quality'], 'files': receipt['files'],
                  'scope': 'complete decode and encoding fidelity; geometry/visibility algorithms also have separate behavioral tests; human semantics remains required'}
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k not in ['decoded_frame_sha256', 'files']}), flush=True)
    metadata_audit = validate_metadata_set([p / 'metadata.json' for p in directories], expected_commit=commit)
    report = {'schema': 'task492-output-media-audit/1', 'passed': True, 'producing_commit': commit,
              'samples': results, 'metadata_audit': metadata_audit, 'sample_count': len(results),
              'payload_object_count': 5 * len(results), 'payload_bytes': sum(f['bytes'] for r in results for f in r['files'].values())}
    write_json_new(args.report, report)


if __name__ == '__main__':
    main()
