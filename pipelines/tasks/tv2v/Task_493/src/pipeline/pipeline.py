"""Inventory-driven four-file generation and same-entrypoint annual rehearsal."""
import concurrent.futures
import hashlib
import json
import os
import resource
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from .config import (CHANNELS, FPS, FRAME_COUNT, MAX_GAP_US, MAX_JOIN_US,
                     PIPELINE_VERSION, PROMPT, RAW_PREFIX, SIZE, TASK_ID,
                     TASK_NAME, split_for_year)
from .render import encode, input_rgb, inspect_video, target_rgb
from .timestamps import observation

FILES = {'input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json'}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def build_metadata(source, candidate, commit):
    year = candidate['year']
    pairs = np.asarray(candidate['pairs'], dtype=np.int64)
    if pairs.shape != (FRAME_COUNT, 7):
        raise ValueError('candidate must contain exactly 81 four-channel pairs')
    gaps = np.diff(pairs[:, 4:7], axis=0)
    if (gaps <= 0).any() or (gaps > MAX_GAP_US).any():
        raise ValueError('candidate crosses the frozen one-hour run boundary')
    if (np.abs(pairs[:, 6] - pairs[:, 5]) > MAX_JOIN_US).any():
        raise ValueError('candidate exceeds the 60-second pairing bound')
    if any(len(set(pairs[:, col])) != FRAME_COUNT for col in range(7)):
        raise ValueError('candidate reuses a frame, schedule or observation timestamp')
    bindings = set()
    frames = []
    for pair in pairs:
        observations = {}
        hmi_geometry = None
        for col, channel in enumerate(CHANNELS):
            store = 'sdomlv2.zarr' if channel == '171A' else 'sdomlv2_hmi.zarr'
            scale = 'utc' if channel == '171A' else 'tai'
            attrs = source.attrs(store, year, channel)
            index = int(pair[col])
            raw_obs, raw_rec = attrs['T_OBS'][index], attrs['T_REC'][index]
            instant, utc = observation(raw_obs, scale)
            rec_instant, rec_utc = observation(raw_rec, scale)
            expected = int(pair[6 if channel == '171A' else 5])
            if instant != expected or (channel != '171A' and rec_instant != int(pair[4])):
                raise ValueError('candidate index disagrees with exact Raw timestamps')
            quality = int(attrs['QUALITY'][index]) & 0xffffffff
            unit = attrs['PIXLUNIT'][index]
            if quality != 0 or unit != ('DN/s' if channel == '171A' else 'Gauss'):
                raise ValueError('quality/units changed from the audited candidate')
            wavelength = float(attrs['WAVELNTH'][index])
            if wavelength != (171.0 if channel == '171A' else 6173.0):
                raise ValueError('publisher wavelength does not match the requested instrument band')
            wcs_keys = ('CDELT1', 'CDELT2', 'CRPIX1', 'CRPIX2', 'CROTA2')
            geometry = np.asarray([attrs[k][index] for k in wcs_keys], dtype=float)
            if (not np.isfinite(geometry).all() or (geometry[:2] <= 0).any()
                    or abs(geometry[4]) >= 1e-9):
                raise ValueError('invalid or rotated publisher WCS')
            if channel == 'Bx':
                hmi_geometry = geometry
            elif channel != '171A' and not np.allclose(geometry, hmi_geometry, atol=1e-8, rtol=0):
                raise ValueError('HMI component WCS mismatch')
            elif channel == '171A' and (
                    not np.allclose(hmi_geometry[:2], geometry[:2], rtol=0.01, atol=0)
                    or np.max(np.abs(geometry[2:4] - hmi_geometry[2:4])) > 1):
                raise ValueError('cross-instrument WCS mismatch')
            attrs_relative = f'{store}/{year}/{channel}/.zattrs'
            pixel_relative = f'{store}/{year}/{channel}/{index // 15}.0.0'
            bindings.update((attrs_relative, pixel_relative))
            observations[channel] = {'zarr_index': index, 'chunk': pixel_relative,
                                     'in_chunk_index': index % 15, 't_rec': raw_rec,
                                     't_obs': raw_obs, 't_rec_utc': rec_utc,
                                     't_obs_utc': utc, 'quality_uint32': quality,
                                     'unit': unit, 'wavelength_angstrom': wavelength,
                                     'wcs': {k: float(v) for k, v in zip(wcs_keys, geometry)}}
        frames.append({'observations': observations,
                       'aia_minus_hmi_seconds': int(pair[6] - pair[5]) / 1_000_000})
    optional = {'year': year, 'run_id': candidate['run_id'],
                'window_ordinal': candidate['window_ordinal'],
                'observations': frames,
                'source_objects': [source.binding(p) for p in sorted(bindings)],
                'hmi_nominal_gaps_seconds': (gaps[:, 0] / 1_000_000).tolist(),
                'hmi_observation_gaps_seconds': (gaps[:, 1] / 1_000_000).tolist(),
                'aia_observation_gaps_seconds': (gaps[:, 2] / 1_000_000).tolist()}
    metadata = {
        'schema_version': '1.2', 'sample_id': candidate['sample_id'],
        'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'v2v'},
        'source': {'dataset': 'SDO Machine Learning Dataset v2',
                   'split': split_for_year(year), 'sample_id': candidate['sample_id'],
                   'uri': 's3://__OMNI_TV2V_BUCKET__/' + RAW_PREFIX},
        'media': {role: {'file': f'{role}_video.mp4', 'width': SIZE, 'height': SIZE,
                         'fps': FPS, 'num_frames': FRAME_COUNT} for role in ('input', 'target')},
        'pipeline': {'name': TASK_NAME, 'version': PIPELINE_VERSION, 'commit': commit},
        'optional': optional, 'identity': {'sample_fingerprint': ''}}
    metadata['identity']['sample_fingerprint'] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, expected_commit=commit, require_1_2=True)
    return metadata


def validate_sample(path, metadata, receipt=None):
    if {p.name for p in path.iterdir()} != FILES or any(not p.is_file() or not p.stat().st_size for p in path.iterdir()):
        raise ValueError('sample does not contain exactly four nonempty regular files')
    actual = json.loads((path / 'metadata.json').read_text())
    validate_metadata(actual, sample_id=path.name, expected_commit=metadata['pipeline']['commit'], require_1_2=True)
    if actual != metadata or (path / 'prompt.txt').read_bytes() != PROMPT.encode():
        raise ValueError('existing output has a different logical identity or prompt')
    media = {role: inspect_video(path / f'{role}_video.mp4') for role in ('input', 'target')}
    if media['input']['sha256'] == media['target']['sha256']:
        raise ValueError('input and target media are unexpectedly identical')
    files = {name: {'bytes': (path / name).stat().st_size, 'sha256': sha_file(path / name)} for name in sorted(FILES)}
    if receipt is not None and receipt['files'] != files:
        raise ValueError('existing sample bytes differ from the immutable local receipt')
    return {'files': files, 'media': media, 'fingerprint': actual['identity']['sample_fingerprint']}


def generate_one(source, candidate, commit, output):
    sample_id = candidate['sample_id']
    if Path(sample_id).name != sample_id or sample_id in ('.', '..'):
        raise ValueError('unsafe sample ID')
    destination = output / sample_id
    receipts = output / '.receipts'
    locks = output / '.locks'
    staging = output / '.staging'
    for directory in (receipts, locks, staging):
        directory.mkdir(parents=True, exist_ok=True)
    lock = locks / sample_id
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    temporary = None
    try:
        metadata = build_metadata(source, candidate, commit)
        receipt_path = receipts / f'{sample_id}.json'
        if destination.exists():
            if not receipt_path.is_file():
                raise ValueError('existing sample has no trusted byte receipt; refusing overwrite')
            old = json.loads(receipt_path.read_text())
            report = validate_sample(destination, metadata, old)
            return {'sample_id': sample_id, 'status': 'skipped', **report}
        if receipt_path.exists():
            raise ValueError('receipt exists without its sample; explicit recovery is required')
        temporary = staging / f'{sample_id}-{uuid.uuid4().hex}'
        temporary.mkdir()
        pairs = candidate['pairs']
        year = candidate['year']

        def inputs():
            for pair in pairs:
                yield input_rgb([source.frame('sdomlv2_hmi.zarr', year, ch, pair[i]) for i, ch in enumerate(CHANNELS[:3])])

        def targets():
            for pair in pairs:
                yield target_rgb(source.frame('sdomlv2.zarr', year, '171A', pair[3]))

        encode(temporary / 'input_video.mp4', inputs())
        encode(temporary / 'target_video.mp4', targets())
        (temporary / 'prompt.txt').write_bytes(PROMPT.encode('utf-8'))
        (temporary / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        # Validate before publication; validation takes the explicit identity
        # because staging directories intentionally have unpredictable names.
        for role in ('input', 'target'):
            inspect_video(temporary / f'{role}_video.mp4')
        if destination.exists():
            raise ValueError('destination appeared during generation; refusing overwrite')
        os.rename(temporary, destination)
        temporary = None
        report = validate_sample(destination, metadata)
        with receipt_path.open('x') as f:
            json.dump({'commit': commit, **report}, f, indent=2)
            f.write('\n')
        return {'sample_id': sample_id, 'status': 'created', **report}
    finally:
        if temporary is not None and temporary.exists():
            shutil.rmtree(temporary)  # This invocation's unpublished scratch only.
        lock.unlink()


def generate(source, repository, output, num_samples=None, year=None, sample_ids=None, workers=1):
    commit = resolve_clean_commit(repository)
    if num_samples is not None and (isinstance(num_samples, bool) or num_samples <= 0):
        raise ValueError('--num-samples must be a positive integer')
    if not 1 <= workers <= 4:
        raise ValueError('--workers must be between one and four')
    candidates = source.candidates
    if year is not None:
        candidates = [c for c in candidates if c['year'] == year]
    if sample_ids:
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError('sample selectors must be unique')
        allowed = set(sample_ids)
        candidates = [c for c in candidates if c['sample_id'] in allowed]
        if len(candidates) != len(allowed):
            raise ValueError('unknown or incompatible sample selector')
    if num_samples is not None:
        candidates = candidates[:num_samples]
    if not candidates:
        raise ValueError('selection contains no candidates')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    results = []
    # Selection is frozen before inspecting output state: repeat first-N skips
    # that same first N and cannot silently create the next N.
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(candidates), workers):
            batch = candidates[start:start + workers]
            jobs = [pool.submit(generate_one, source, c, commit, output) for c in batch]
            for job in jobs:
                r = job.result()
                results.append(r)
                print(canonical({'sample_id': r['sample_id'], 'status': r['status']}), flush=True)
    return {'commit': commit, 'pipeline_version': PIPELINE_VERSION,
            'selected_sample_ids': [c['sample_id'] for c in candidates],
            'created': sum(r['status'] == 'created' for r in results),
            'skipped': sum(r['status'] == 'skipped' for r in results),
            'source_lock': source.lock, 'results': results,
            'elapsed_seconds': time.monotonic() - started,
            'peak_rss_platform_units': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'source_metrics': source.metrics(),
            'raw_downloaded_bytes': source.downloaded_bytes, 'cache_hits': source.cache_hits}
