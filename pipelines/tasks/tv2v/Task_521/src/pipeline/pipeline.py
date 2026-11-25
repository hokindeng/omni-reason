"""One bounded candidate/renderer path for Validation and later authorized Full."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from . import config
from .intphys_source import ARCHIVES, inspect_scene, scenes
from .media import audit_video, encode, sha256, source_frames
from .storage import fetch_source, output_prefix, publish


def metadata_for(row, source, commit):
    metadata = {
        'schema_version': '1.2', 'sample_id': row['sample_id'],
        'task': {'id': config.TASK_ID, 'name': config.TASK_NAME, 'modality': 'v2v'},
        'source': {'dataset': 'IntPhys original train 2019', 'split': 'train',
                   'sample_id': row['scene_id'], 'uri': source['uri']},
        'media': {role: {'file': role + '_video.mp4', 'width': 288, 'height': 288,
                         'fps': config.PRESENTATION_FPS, 'num_frames': 81}
                  for role in ('input', 'target')},
        'pipeline': {'name': config.PIPELINE_NAME, 'version': config.VERSION, 'commit': commit},
        'optional': {'source_native_fps': None, 'source_time_basis': 'unknown; sequential source frame indices only',
                     'raw_version_id': source['version_id'], 'raw_sha256': source['sha256'],
                     'rgb_source_sha256': row['rgb_sha256'],
                     'depth_mm_source_sha256': row['depth_mm_sha256'],
                     'status_sha256': row['status_sha256'],
                     'depth_mm_quantiles': row['depth_mm_quantiles'],
                     'upper_endpoint_fraction': row['upper_endpoint_fraction'],
                     'objects': row['objects'], 'occluders': row['occluders'],
                     'changed_pixels_mean': row['changed_pixels_mean']},
        'identity': {'sample_fingerprint': ''}}
    metadata['identity']['sample_fingerprint'] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=row['sample_id'], expected_commit=commit, require_1_2=True)
    return metadata


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def check_existing(directory, receipt_path, expected_metadata, inventory_digest):
    if not directory.exists():
        return False
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError('unexpected output path type')
    if set(p.name for p in directory.iterdir()) != set(config.FILES):
        raise ValueError('existing sample is incomplete or has extra files')
    if any((directory / name).is_symlink() for name in config.FILES):
        raise ValueError('symlink output is not a retained sample')
    if (directory / 'metadata.json').read_bytes() != json_bytes(expected_metadata):
        raise ValueError('existing sample has different logical or producing identity')
    if (directory / 'prompt.txt').read_bytes() != config.PROMPT.encode():
        raise ValueError('existing prompt drift')
    receipt = json.loads(receipt_path.read_text())
    if (receipt['inventory_sha256'] != inventory_digest
            or receipt['commit'] != expected_metadata['pipeline']['commit']
            or receipt['sample_id'] != expected_metadata['sample_id']):
        raise ValueError('existing sample receipt identity mismatch')
    for name in config.FILES:
        path = directory / name
        if (sha256(path) != receipt['files'][name]['sha256']
                or path.stat().st_size != receipt['files'][name]['bytes']):
            raise ValueError('existing output bytes differ from QC receipt')
    return True


def build_sample(row, data, source, commit, inventory_digest, output_dir, audit_dir):
    started = time.monotonic()
    observed = inspect_scene(row['scene_id'], data, row['archive'])
    if not observed['accepted'] or any(row.get(key) != value for key, value in observed.items()):
        raise ValueError('scene content differs from frozen census: ' + row['scene_id'])
    metadata = metadata_for(row, source, commit)
    destination = output_dir / row['sample_id']
    receipt_path = audit_dir / (row['sample_id'] + '.json')
    if check_existing(destination, receipt_path, metadata, inventory_digest):
        return {'sample_id': row['sample_id'], 'status': 'skipped', 'output_writes': 0}
    staging = Path(tempfile.mkdtemp(prefix='task521-' + row['sample_id'] + '-', dir=audit_dir))
    try:
        for role in ('input', 'target'):
            encode(staging / (role + '_video.mp4'), source_frames(data, role))
        (staging / 'prompt.txt').write_bytes(config.PROMPT.encode())
        (staging / 'metadata.json').write_bytes(json_bytes(metadata))
        qc = {role: audit_video(staging / (role + '_video.mp4'), source_frames(data, role))
              for role in ('input', 'target')}
        files = {name: {'bytes': (staging / name).stat().st_size, 'sha256': sha256(staging / name)}
                 for name in config.FILES}
        receipt = {'schema': 'task521-sample-qc/1', 'sample_id': row['sample_id'],
                   'commit': commit, 'inventory_sha256': inventory_digest,
                   'source_scene_id': row['scene_id'], 'files': files, 'media': qc}
        payload = json_bytes(receipt)
        if receipt_path.exists():
            if receipt_path.read_bytes() != payload:
                raise ValueError('replayed sample differs from pre-publication QC receipt')
        else:
            with receipt_path.open('xb') as receipt_file:
                receipt_file.write(payload)
                receipt_file.flush()
                os.fsync(receipt_file.fileno())
        if destination.exists():
            raise ValueError('sample destination appeared during generation')
        staging.rename(destination)
        return {'sample_id': row['sample_id'], 'status': 'generated', 'output_writes': 4,
                'generation_and_qc_seconds': time.monotonic() - started}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def select_rows(inventory, num_samples=None, scene_ids=None, minimum=1000):
    rows = inventory['accepted']
    if len(rows) != inventory['accepted_count'] or len(rows) < minimum:
        raise ValueError('incomplete or below-minimum frozen source inventory')
    if [r['scene_id'] for r in rows] != sorted({r['scene_id'] for r in rows}):
        raise ValueError('inventory candidate order or identity mismatch')
    if [r['sample_id'] for r in rows] != ['intphys_train_' + r['scene_id'] for r in rows]:
        raise ValueError('inventory stable source-derived ID mismatch')
    if num_samples is not None and scene_ids:
        raise ValueError('first-N and exact selectors are mutually exclusive')
    if num_samples is not None:
        if num_samples < 1:
            raise ValueError('num-samples must be positive')
        return rows[:num_samples]
    if scene_ids:
        selected = set(scene_ids)
        if len(selected) != len(scene_ids):
            raise ValueError('duplicate exact selector')
        if selected - {r['scene_id'] for r in rows}:
            raise ValueError('selector is absent or rejected by census')
        return [row for row in rows if row['scene_id'] in selected]
    return rows


def generate(repository, inventory_path, source_dir, output_dir, audit_dir,
             num_samples=None, scene_ids=None, jobs=1, s3_prefix=None,
             release_source_cache=False, release_published_samples=False, physical_rehearsal=False):
    if jobs not in (1, 2):
        raise ValueError('supported bounded worker counts are 1 and 2')
    if s3_prefix:
        output_prefix(s3_prefix)
    if (release_source_cache or release_published_samples) and not s3_prefix:
        raise ValueError('cache release requires exact-version output publication and readback')
    commit = resolve_clean_commit(repository)
    inventory_digest = sha256(inventory_path)
    inventory = json.loads(inventory_path.read_text())
    schema = 'task521-physical-shard-inventory/1' if physical_rehearsal else 'task521-source-inventory/1'
    if inventory.get('schema') != schema:
        raise ValueError('unknown source inventory schema')
    sources = {source['archive']: source for source in inventory['sources']}
    if physical_rehearsal:
        if len(sources) != 1 or set(sources) - set(ARCHIVES):
            raise ValueError('physical rehearsal requires exactly one known complete shard')
        if (num_samples is None and not scene_ids) or (num_samples is not None and not 1 <= num_samples <= 8) or len(scene_ids or []) > 8:
            raise ValueError('physical rehearsal must explicitly select one to eight scenes')
        if s3_prefix and '/final/' in s3_prefix:
            raise ValueError('physical rehearsal is forbidden from canonical Final')
    elif set(sources) != set(ARCHIVES):
        raise ValueError('all four publisher sources must be bound')
    rows = select_rows(inventory, num_samples, scene_ids, minimum=1 if physical_rehearsal else 1000)
    output_dir, audit_dir = output_dir.resolve(), audit_dir.resolve()
    if (output_dir == audit_dir or output_dir in audit_dir.parents
            or audit_dir in output_dir.parents):
        raise ValueError('sample outputs and audit receipts must be separate directories')
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    source_dir = source_dir.resolve()
    source_dir.mkdir(parents=True, exist_ok=True)
    results = []
    def finish(result, publication=None):
        if s3_prefix:
            directory = output_dir / result['sample_id']
            receipt = json.loads((audit_dir / (result['sample_id'] + '.json')).read_text())
            if publication is None:
                publication = publish(directory if directory.exists() else None, receipt, s3_prefix)
            if publication is None:
                raise ValueError('publication did not finish every sample object')
            payload = json_bytes(publication)
            record_path = audit_dir / (result['sample_id'] + '.s3-' + hashlib.sha256(payload).hexdigest() + '.json')
            if record_path.exists():
                if record_path.read_bytes() != payload:
                    raise ValueError('publication receipt conflict')
            else:
                with record_path.open('xb') as stream:
                    stream.write(payload)
            result['s3_writes'] = publication['s3_writes']
            if release_published_samples and directory.exists():
                shutil.rmtree(directory)
        results.append(result)

    # Every invocation for this output root shares this lock, even with another audit-dir.
    with (output_dir.parent / ('.' + output_dir.name + '.task521.lock')).open('a') as lock, \
            (source_dir / '.task521-source.lock').open('a') as source_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(source_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = {}
        for row in rows:
            metadata = metadata_for(row, sources[row['archive']], commit)
            receipt_path = audit_dir / (row['sample_id'] + '.json')
            if s3_prefix and receipt_path.exists() and not (output_dir / row['sample_id']).exists():
                receipt = json.loads(receipt_path.read_text())
                if (receipt['inventory_sha256'] != inventory_digest or receipt['commit'] != commit
                        or receipt['sample_id'] != row['sample_id']
                        or receipt['files']['metadata.json']['sha256'] != hashlib.sha256(json_bytes(metadata)).hexdigest()):
                    raise ValueError('remote resume receipt has different sample identity')
                publication = publish(None, receipt, s3_prefix)
                if publication is not None:
                    finish({'sample_id': row['sample_id'], 'status': 'remote-skipped', 'output_writes': 0}, publication)
                    continue
            if check_existing(output_dir / row['sample_id'], audit_dir / (row['sample_id'] + '.json'),
                              metadata, inventory_digest):
                finish({'sample_id': row['sample_id'], 'status': 'skipped', 'output_writes': 0})
            else:
                pending[row['scene_id']] = row
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for archive in config.SOURCE_ARCHIVE_ORDER:
                if archive not in sources:
                    continue
                needed = {sid: row for sid, row in pending.items() if row['archive'] == archive}
                if not needed:
                    cached = source_dir / archive
                    if release_source_cache and cached.exists():
                        fetch_source(sources[archive], source_dir).unlink()
                    continue
                path = fetch_source(sources[archive], source_dir)
                futures = []
                for sid, data in scenes(path):
                    if sid not in needed:
                        continue
                    row = needed.pop(sid)
                    futures.append(pool.submit(build_sample, row, data, sources[archive], commit,
                                               inventory_digest, output_dir, audit_dir))
                    if len(futures) >= jobs:
                        finish(futures.pop(0).result())
                    if not needed:
                        break
                for future in futures:
                    finish(future.result())
                if needed:
                    raise ValueError('frozen candidate missing from physical archive')
                if release_source_cache:
                    path.unlink()
    return {'schema': 'task521-generation-result/1', 'commit': commit,
            'scope': 'physical-shard-rehearsal' if physical_rehearsal else 'frozen-all-source-selection',
            'inventory_sha256': inventory_digest, 'selected_sample_ids': [r['sample_id'] for r in rows],
            'results': sorted(results, key=lambda r: r['sample_id']),
            'output_writes': sum(r['output_writes'] for r in results),
            's3_writes': sum(r.get('s3_writes', 0) for r in results)}
