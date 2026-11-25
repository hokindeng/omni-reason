"""Inventory-driven publisher-video continuation, with bounded source caching."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import threading
import uuid

import boto3
import numpy as np
from botocore.exceptions import ClientError

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from src.pipeline.source import inspect_example, read_record, read_versioned_record

TASK_ROOT = Path(__file__).resolve().parents[2]
FILES = {'input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(temp, path)


def s3_parts(uri):
    bucket, key = uri.removeprefix('s3://').split('/', 1)
    if not uri.startswith('s3://') or bucket != '__OMNI_TV2V_BUCKET__':
        raise ValueError('Unexpected source namespace')
    return bucket, key


def get_frozen(s3, spec, cache):
    """Download one exact version, with a strict free-space reserve and digest."""
    path = cache / spec['sha256']
    lock = cache / (spec['sha256'] + '.lock')
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if path.exists():
            if path.stat().st_size != spec['bytes'] or digest(path) != spec['sha256']:
                raise ValueError('Existing source cache differs from frozen identity')
            return path
        bucket, key = s3_parts(spec['uri'])
        temp = path.with_name(path.name + '.part')
        have = temp.stat().st_size if temp.exists() else 0
        if have > spec['bytes']:
            raise ValueError('Oversize partial cache')
        # Unlink reclamation can lag a completed shard. Retain the reserve and
        # briefly recheck actual availability instead of weakening the bound.
        for _ in range(20):
            if shutil.disk_usage(cache).free >= spec['bytes'] - have + 2 * 1024**3:
                break
            time.sleep(1)
        else:
            raise ValueError('Source download would violate 2 GiB disk reserve')
        if have < spec['bytes']:
            response = s3.get_object(Bucket=bucket, Key=key, VersionId=spec['version_id'], Range=f'bytes={have}-')
            with response['Body'] as stream, temp.open('ab') as out:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    out.write(block)
        if temp.stat().st_size != spec['bytes'] or digest(temp) != spec['sha256']:
            raise ValueError('Downloaded source identity mismatch')
        os.replace(temp, path)
        return path


def metadata(config, row, commit):
    raw = config['raw_objects'][row['object']]
    variant, split = row['object'].split('/')[1:]
    split = split.removesuffix('.tfrecord')
    media = lambda role: dict(file=role + '_video.mp4', width=64, height=64, fps=10.0, num_frames=81)
    result = {
        'schema_version': '1.2',
        'sample_id': row['sample_id'],
        'task': {'id': 'Task_495', 'name': config['task_name'], 'modality': 'v2v'},
        'source': {'dataset': 'DM Hamiltonian Dynamics Suite / MuJoCo Room', 'split': split,
                   'sample_id': f'{variant}/{split}/{row["record_index"]:06d}', 'uri': raw['uri']},
        'media': {'input': media('input'), 'target': media('target')},
        'pipeline': {'name': config['task_name'], 'version': config['version'], 'commit': commit},
        'optional': {'trajectory': variant, 'record_index': row['record_index'],
                     'record_sha256': row['record_sha256'], 'trajectory_rgb_sha256': row['image_sha256'],
                     'initial_frame_group': row['first_frame_sha256'], 'source_version_id': raw['version_id']},
        'identity': {},
    }
    result['identity']['sample_fingerprint'] = compute_sample_fingerprint(result)
    validate_metadata(result, sample_id=row['sample_id'], expected_commit=commit, require_1_2=True)
    return result


def probe(path, ffprobe):
    data = json.loads(subprocess.check_output([ffprobe, '-v', 'error', '-show_streams', '-count_frames', '-of', 'json', str(path)]))
    streams = data['streams']
    if len(streams) != 1:
        raise ValueError('Unexpected media stream')
    stream = streams[0]
    if (stream['codec_name'], stream['width'], stream['height'], stream.get('pix_fmt'), int(stream['nb_read_frames'])) != ('h264', 64, 64, 'yuv420p', 81):
        raise ValueError('Media properties differ from contract')
    numerator, denominator = map(int, stream['avg_frame_rate'].split('/'))
    if numerator / denominator != 10:
        raise ValueError('Presentation FPS mismatch')


def decode(path, ffmpeg):
    content = subprocess.check_output([ffmpeg, '-v', 'error', '-threads', '1', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '1', '-'])
    if len(content) != 81 * 64 * 64 * 3:
        raise ValueError('Decoded frame count mismatch')
    return np.frombuffer(content, np.uint8).reshape(81, 64, 64, 3)


def validate_existing(folder, expected, prompt, receipt, ffmpeg, ffprobe):
    if {p.name for p in folder.iterdir()} != FILES or any(not p.is_file() or p.stat().st_size == 0 for p in folder.iterdir()):
        raise ValueError('Existing sample violates exactly four nonempty files')
    if json.loads((folder / 'metadata.json').read_text()) != expected or (folder / 'prompt.txt').read_bytes() != prompt:
        raise ValueError('Existing sample has a different recipe or producing commit')
    if not receipt.exists():
        raise ValueError('Existing sample lacks its external immutable hash receipt')
    record = json.loads(receipt.read_text())
    observed = {name: digest(folder / name) for name in sorted(FILES)}
    if record.get('sha256') != observed or record.get('metadata') != expected:
        raise ValueError('Existing output content differs from receipt')
    for role in ('input', 'target'):
        probe(folder / (role + '_video.mp4'), ffprobe)
        decode(folder / (role + '_video.mp4'), ffmpeg)
    return record


def encode(frames, path, ffmpeg):
    command = [ffmpeg, '-v', 'error', '-nostdin', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '64x64', '-r', '10', '-i', '-',
               '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '12', '-pix_fmt', 'yuv420p', '-threads', '1',
               '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:v', '+bitexact', '-movflags', '+faststart', str(path)]
    subprocess.run(command, input=frames.tobytes(), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def create_sample(config, row, source_path, output, audit, commit, ffmpeg, ffprobe, example_loader=None):
    sid = row['sample_id']
    folder = output / sid
    receipt = audit / 'receipts' / (sid + '.json')
    expected = metadata(config, row, commit)
    prompt = config['prompt'].encode()
    with (audit / 'locks' / (sid + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if folder.exists():
            return {'sample_id': sid, 'created': False, 'receipt': validate_existing(folder, expected, prompt, receipt, ffmpeg, ffprobe)}
        if example_loader is not None:
            example = example_loader()
        else:
            with source_path.open('rb') as source:
                example = read_record(source, row)
        qc = inspect_example(example)
        if qc['reasons'] or any(qc[key] != row[key] for key in ('image_sha256', 'first_frame_sha256', 'camera_sha256')):
            raise ValueError('Selected source no longer matches eligible inventory')
        image = example['image']
        # Each original RGB pixel occupies one 2x2 chroma footprint; no new image detail is inferred.
        canvas = image[:162].repeat(2, axis=1).repeat(2, axis=2)
        if shutil.disk_usage(output).free < 2 * 1024**3 + 4 * 1024**2:
            raise ValueError('Output would violate the 2 GiB disk reserve')
        temp = audit / 'partial' / (sid + '.' + uuid.uuid4().hex)
        temp.mkdir()
        errors = {}
        for role, begin, end in [('input', 0, 81), ('target', 81, 162)]:
            path = temp / (role + '_video.mp4')
            encode(canvas[begin:end], path, ffmpeg)
            probe(path, ffprobe)
            decoded = decode(path, ffmpeg)
            mae = np.abs(decoded.astype(float) - canvas[begin:end]).mean((1, 2, 3))
            errors[role] = {'mean_mae': float(mae.mean()), 'max_frame_mae': float(mae.max())}
            if mae.mean() > 3 or mae.max() > 5:
                raise ValueError('Codec changed source RGB beyond frozen tolerance')
        (temp / 'prompt.txt').write_bytes(prompt)
        (temp / 'metadata.json').write_text(json.dumps(expected, ensure_ascii=False, indent=2) + '\n')
        record = {'sample_id': sid, 'metadata': expected, 'sha256': {name: digest(temp / name) for name in sorted(FILES)},
                  'bytes': {name: (temp / name).stat().st_size for name in sorted(FILES)}, 'codec_error': errors}
        # Receipt-before-rename makes a killed writer resumable while published folders remain complete.
        save_json(receipt, record)
        os.rename(temp, folder)
        return {'sample_id': sid, 'created': True, 'receipt': record}


def publish_sample(s3, folder, record, prefix):
    bucket, key = s3_parts(prefix.rstrip('/') + '/')
    results = []
    for name in sorted(FILES):
        path = folder / name
        object_key = key + folder.name + '/' + name
        sha = record['sha256'][name]
        try:
            head = s3.head_object(Bucket=bucket, Key=object_key)
        except ClientError as error:
            if error.response['Error']['Code'] not in ('404', 'NoSuchKey', 'NotFound'):
                raise
            head = None
        created = False
        if head is None:
            with path.open('rb') as stream:
                try:
                    s3.put_object(Bucket=bucket, Key=object_key, Body=stream, IfNoneMatch='*', ServerSideEncryption='AES256',
                                  Metadata={'sha256': sha}, Tagging='Owner=task-owner&Task=Task_495')
                    created = True
                except ClientError as error:
                    if error.response['Error']['Code'] not in ('PreconditionFailed', '412'):
                        raise
            head = s3.head_object(Bucket=bucket, Key=object_key)
        version = head.get('VersionId')
        if not version or version == 'null' or head['ContentLength'] != path.stat().st_size or head['Metadata'].get('sha256') != sha or head.get('ServerSideEncryption') != 'AES256':
            raise ValueError('Remote sample collision')
        tags = s3.get_object_tagging(Bucket=bucket, Key=object_key, VersionId=version)['TagSet']
        if not {'Owner': 'task-owner', 'Task': 'Task_495'}.items() <= {tag['Key']: tag['Value'] for tag in tags}.items():
            raise ValueError('Remote ownership tags differ')
        response = s3.get_object(Bucket=bucket, Key=object_key, VersionId=version)
        with response['Body'] as stream:
            body = stream.read()
        if hashlib.sha256(body).hexdigest() != sha:
            raise ValueError('Remote exact-version readback failed')
        results.append({'key': object_key, 'version_id': version, 'sha256': sha, 'bytes': len(body), 'created': created})
    return results


def resume_remote(s3, prefix, row, config, commit, audit):
    """Verify evicted local payloads from their retained receipt and S3 versions."""
    receipt = audit / 'receipts' / (row['sample_id'] + '.json')
    if not receipt.exists():
        return None
    record = json.loads(receipt.read_text())
    if record['metadata'] != metadata(config, row, commit):
        raise ValueError('Remote resume receipt belongs to a different recipe')
    bucket, key = s3_parts(prefix.rstrip('/') + '/')
    results = []
    for name in sorted(FILES):
        object_key = key + row['sample_id'] + '/' + name
        try:
            head = s3.head_object(Bucket=bucket, Key=object_key)
        except ClientError as error:
            if error.response['Error']['Code'] in ('404', 'NoSuchKey', 'NotFound'):
                return None  # Interrupted first publication: regenerate and conditionally finish.
            raise
        sha = record['sha256'][name]
        version = head.get('VersionId')
        if not version or version == 'null' or head['ContentLength'] != record['bytes'][name] or head['Metadata'].get('sha256') != sha or head.get('ServerSideEncryption') != 'AES256':
            raise ValueError('Remote resume identity collision')
        tags = s3.get_object_tagging(Bucket=bucket, Key=object_key, VersionId=version)['TagSet']
        if not {'Owner': 'task-owner', 'Task': 'Task_495'}.items() <= {tag['Key']: tag['Value'] for tag in tags}.items():
            raise ValueError('Remote ownership tags differ')
        response = s3.get_object(Bucket=bucket, Key=object_key, VersionId=version)
        with response['Body'] as stream:
            body = stream.read()
        if hashlib.sha256(body).hexdigest() != sha:
            raise ValueError('Remote resume readback differs from immutable receipt')
        results.append({'key': object_key, 'version_id': version, 'sha256': sha, 'bytes': len(body), 'created': False})
    return {'sample_id': row['sample_id'], 'created': False, 'receipt': record, 'remote': results}


def main():
    parser = argparse.ArgumentParser(__doc__)
    runtime_root = Path(os.environ.get('TV2V_RUNTIME_ROOT', str(Path.home() / '.cache' / 'tv2v' / TASK_ROOT.name)))
    parser.add_argument('--num-samples', type=int)
    parser.add_argument('--selectors', type=Path)
    parser.add_argument('--source-object', choices=None)
    parser.add_argument('--census-only', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--cache', type=Path, default=runtime_root / 'cache')
    parser.add_argument('--output', type=Path, default=runtime_root / 'output')
    parser.add_argument('--audit-dir', type=Path, default=runtime_root / 'audit')
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    parser.add_argument('--s3-prefix')
    parser.add_argument('--range-reads', action='store_true', help='Exact-version record ranges for explicit review selectors only; whole-source census/shard rehearsal still use full objects')
    parser.add_argument('--release-published', action='store_true', help='Release only verified local payload copies after complete S3 readback; keep receipts for remote resume')
    args = parser.parse_args()
    from src.pipeline.config import load_config
    config = load_config()
    if args.range_reads and (args.selectors is None or args.census_only):
        parser.error('range-reads is restricted to explicit review selectors')
    if args.release_published and (not args.s3_prefix or args.census_only):
        parser.error('release-published requires output publication')
    if not 1 <= args.workers <= 8:
        parser.error('workers must be 1..8')
    if sum(value is not None for value in (args.num_samples, args.selectors, args.source_object)) > 1:
        parser.error('selection modes are mutually exclusive')
    if args.num_samples is not None and not 1 <= args.num_samples <= config['eligible_count']:
        parser.error('num-samples outside frozen inventory')
    repo = Path(subprocess.check_output(['git', '-C', str(TASK_ROOT), 'rev-parse', '--show-toplevel'], text=True).strip())
    commit = resolve_clean_commit(repo)
    locations = [path.resolve() for path in (args.cache, args.output, args.audit_dir)]
    if any(a.is_relative_to(b) or b.is_relative_to(a) for index, a in enumerate(locations) for b in locations[index + 1:]):
        parser.error('cache, output and audit paths must be separate, non-nested directories')
    for directory in (args.cache, args.output, args.audit_dir):
        if directory.resolve().is_relative_to(repo.resolve()):
            parser.error('runtime files must be outside the clean repository')
        directory.mkdir(parents=True, exist_ok=True)
    for subdir in ('receipts', 'locks', 'partial'):
        (args.audit_dir / subdir).mkdir(exist_ok=True)
    if args.s3_prefix:
        stem = 'Task_495_' + config['task_name']
        allowed = ('s3://__OMNI_TV2V_BUCKET__/validation/' + stem + '/runs/', 's3://__OMNI_TV2V_BUCKET__/final/taxonomy/' + stem + '/')
        if not (args.s3_prefix.startswith(allowed[0]) or args.s3_prefix.rstrip('/') + '/' == allowed[1]):
            parser.error('output prefix outside registered task namespace')
    s3 = boto3.client('s3', region_name='us-east-2')
    inventory_file = get_frozen(s3, config['inventory'], args.cache)
    with gzip.open(inventory_file, 'rt') as stream:
        inventory = json.load(stream)
    rows = inventory['eligible']
    if len(rows) != config['eligible_count'] or len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('Frozen inventory count/ID mismatch')
    if args.census_only:
        if any(value is not None for value in (args.num_samples, args.selectors)):
            parser.error('census-only audits whole source records, not first-N/selectors')
        rows = inventory['records']
    if args.num_samples is not None:
        rows = rows[:args.num_samples]
    elif args.selectors is not None:
        selected = json.loads(args.selectors.read_text())
        if not isinstance(selected, list) or len(set(selected)) != len(selected) or not selected:
            parser.error('selectors must be a nonempty unique list')
        rows = [row for row in rows if row['sample_id'] in set(selected)]
        if len(rows) != len(selected):
            parser.error('unknown selector')
    elif args.source_object is not None:
        rows = [row for row in rows if row['object'] == args.source_object]
        if not rows:
            parser.error('unknown or empty source-object shard')
    if not args.census_only:
        for key, tool in [('ffmpeg_sha256', args.ffmpeg), ('ffprobe_sha256', args.ffprobe)]:
            path = shutil.which(tool)
            if path is None or digest(path) != config['codec'][key]:
                raise ValueError('Unsealed codec binary')
    started = time.time()
    result = {'commit': commit, 'selected': len(rows), 'created': 0, 'skipped': 0, 'samples': [], 'source_qc_count': 0, 'materialized_source_objects': []}
    # A process-level cache lock prevents source eviction while another invocation reads the same shard.
    with (args.cache / 'shard-use.lock').open('a') as cache_lock:
        fcntl.flock(cache_lock, fcntl.LOCK_EX)
        for object_name in sorted({row['object'] for row in rows}):
            source_rows = [row for row in rows if row['object'] == object_name]
            source_path = None
            source_load_lock = threading.Lock()
            def acquire_source():
                nonlocal source_path
                with source_load_lock:
                    if source_path is None:
                        source_path = get_frozen(s3, config['raw_objects'][object_name], args.cache)
                        result['materialized_source_objects'].append(object_name)
                    return source_path
            if args.census_only:
                source_path = acquire_source()
                with source_path.open('rb') as source:
                    for row in source_rows:
                        try:
                            qc = inspect_example(read_record(source, row))
                        except (ValueError, IndexError, OSError) as error:
                            if row['reasons'] != ['decode_or_shape:' + type(error).__name__]:
                                raise
                        else:
                            if any(qc[key] != row[key] for key in qc):
                                raise ValueError('Inventory/source census mismatch')
                        result['source_qc_count'] += 1
            else:
                def work(row):
                    folder = args.output / row['sample_id']
                    if args.release_published and not folder.exists():
                        remote = resume_remote(s3, args.s3_prefix, row, config, commit, args.audit_dir)
                        if remote is not None:
                            return remote
                    loader = (lambda: read_versioned_record(s3, config['raw_objects'][object_name], row)) if args.range_reads else None
                    path = None if folder.exists() or loader is not None else acquire_source()
                    item = create_sample(config, row, path, args.output, args.audit_dir, commit, args.ffmpeg, args.ffprobe, loader)
                    if args.s3_prefix:
                        item['remote'] = publish_sample(s3, args.output / row['sample_id'], item['receipt'], args.s3_prefix)
                    if args.release_published:
                        # Only our exact-four-file, hash-validated local copies are reclaimed.
                        for name in sorted(FILES):
                            (folder / name).unlink()
                        folder.rmdir()
                    return item
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                    # map queues only lightweight rows; decoded frames live inside at most workers jobs.
                    try:
                        for item in pool.map(work, source_rows):
                            result['created' if item['created'] else 'skipped'] += 1
                            result['samples'].append(item)
                            if len(result['samples']) % 100 == 0:
                                print(json.dumps({'done': len(result['samples']), 'created': result['created'], 'seconds': time.time() - started}), flush=True)
                    except BaseException:
                        pool.shutdown(wait=True, cancel_futures=True)
                        raise
            # The only removed content is this hash-verified, replaceable download cache.
            if source_path is not None:
                source_path.unlink()
    result['seconds'] = time.time() - started
    save_json(args.audit_dir / ('run-' + uuid.uuid4().hex + '.json'), result)
    print(json.dumps({key: value for key, value in result.items() if key != 'samples'}, sort_keys=True))


if __name__ == '__main__':
    main()
