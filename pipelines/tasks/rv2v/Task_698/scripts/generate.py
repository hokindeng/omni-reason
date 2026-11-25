#!/usr/bin/env python3
"""Bounded EC2 download -> native FFmpeg audit -> create-only S3 pipeline."""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import generate, sha, TASK_ID, TASK_NAME
from core.base import validate_metadata


def rows(path, shard, shards, limit):
    previous = 0
    count = 0
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            if row['index'] <= previous or Path(row['video']).name != row['video']:
                raise ValueError('manifest requires strictly increasing IDs and safe video filenames')
            previous = row['index']
            if (row['index'] - 1) % shards != shard:
                continue
            yield row
            count += 1
            if limit and count >= limit:
                break


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--commit', required=True)
    p.add_argument('--workers', type=int, default=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 4))
    p.add_argument('--io-workers', type=int, default=8)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shard-count', type=int, default=1)
    p.add_argument('--limit', type=int)
    p.add_argument('--preset', choices=['ultrafast', 'veryfast', 'fast'], default='veryfast')
    p.add_argument('--s3-prefix')
    p.add_argument('--stream-upload', action='store_true')
    p.add_argument('--report', required=True)
    a = p.parse_args()
    if not (a.workers > 0 and a.io_workers > 0 and 0 <= a.shard_index < a.shard_count):
        p.error('invalid concurrency/shard configuration')
    if a.stream_upload and not a.s3_prefix:
        p.error('--stream-upload requires --s3-prefix')
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
    from urllib.parse import urlparse
    s3 = boto3.client('s3', config=Config(max_pool_connections=2*a.io_workers, retries={'mode': 'adaptive', 'max_attempts': 8}))
    cache = Path(a.cache); cache.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def download(row):
        # Full streaming resume must skip expensive downloads/encodes for committed units.
        if a.stream_upload:
            parsed = urlparse(a.s3_prefix)
            sid = f'{TASK_ID}_{TASK_NAME}_{row["index"]:09d}'
            base = parsed.path.lstrip('/')+sid+'/'
            try:
                marker = s3.get_object(Bucket=parsed.netloc, Key=base+'metadata.json')
            except ClientError as error:
                if error.response['Error']['Code'] not in {'404', 'NoSuchKey', 'NotFound'}:
                    raise
            else:
                blob = marker['Body'].read(); m = json.loads(blob)
                validate_metadata(m, sample_id=sid, expected_commit=a.commit)
                if m['optional']['source_object'] != {k:row[k] for k in ['bucket','key','version_id','sha256','size']}:
                    raise ValueError('remote resume source identity conflict')
                expected = dict(m['optional']['payload_sha256'])
                expected.update({r['path']:r['sha256'] for r in m['reference']['assets']})
                expected['metadata.json'] = hashlib.sha256(blob).hexdigest()
                objects = []
                for relative, digest in expected.items():
                    head = s3.head_object(Bucket=parsed.netloc, Key=base+relative)
                    if head.get('Metadata', {}).get('sha256') != digest or head['ContentLength'] <= 0:
                        raise ValueError('remote resume payload identity conflict')
                    objects.append({'key':base+relative,'version_id':head['VersionId'],
                                    'bytes':head['ContentLength'],'sha256':digest})
                return {'sample_id':sid,'resumed':True,'objects':objects,
                        'payload_bytes':sum(o['bytes'] for o in objects),'remote_resume':True}
        path = cache/(row['sha256']+'.mp4')
        if path.exists():
            if path.stat().st_size != row['size'] or sha(path) != row['sha256']:
                raise ValueError('cached Raw identity conflict')
        else:
            r = s3.get_object(Bucket=row['bucket'], Key=row['key'], VersionId=row['version_id'])
            with tempfile.NamedTemporaryFile(dir=cache, prefix='.download-', delete=False) as f:
                part = Path(f.name)
                for data in r['Body'].iter_chunks(1024*1024):
                    f.write(data)
            if part.stat().st_size != row['size'] or sha(part) != row['sha256']:
                raise ValueError('downloaded Raw identity conflict')
            part.rename(path)
        return row, path

    def compute(pair):
        if isinstance(pair, dict):
            return pair
        row, path = pair
        return row, path, generate(row, path, a.output, a.commit, a.preset)

    def publish(result):
        if isinstance(result, dict):
            return result
        row, raw, unit = result
        directory = Path(unit['path'])
        objects = []
        if a.s3_prefix:
            parsed = urlparse(a.s3_prefix)
            if parsed.scheme != 's3' or not parsed.path.endswith('/'):
                raise ValueError('S3 prefix must be slash terminated')
            # metadata last acts as a completion marker; per-file identity admits interrupted resume.
            files = sorted(p for p in directory.rglob('*') if p.is_file() and p.name != 'metadata.json')
            files.append(directory/'metadata.json')
            for file in files:
                key = parsed.path.lstrip('/')+unit['sample_id']+'/'+file.relative_to(directory).as_posix()
                digest = sha(file)
                try:
                    head = s3.head_object(Bucket=parsed.netloc, Key=key)
                except ClientError as error:
                    if error.response['Error']['Code'] not in {'404','NoSuchKey','NotFound'}:
                        raise
                    with file.open('rb') as body:
                        response = s3.put_object(Bucket=parsed.netloc, Key=key, Body=body,
                            IfNoneMatch='*', Metadata={'sha256':digest}, Tagging='Owner=task-owner')
                    version = response['VersionId']
                else:
                    version = head['VersionId']
                response = s3.get_object(Bucket=parsed.netloc, Key=key, VersionId=version)
                h = hashlib.sha256(); size = 0
                for data in response['Body'].iter_chunks(1024*1024):
                    h.update(data); size += len(data)
                if h.hexdigest() != digest or size != file.stat().st_size:
                    raise ValueError(f'existing/readback S3 byte conflict: {key}')
                objects.append({'key':key,'version_id':version,'bytes':size,'sha256':digest})
        record = {k:unit[k] for k in ['sample_id','resumed']}
        record['objects'] = objects
        record['payload_bytes'] = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
        if a.stream_upload:
            # Both paths were created by this invocation's task scratch workflow.
            shutil.rmtree(directory)
            raw.unlink()
        return record

    iterator = iter(rows(a.manifest, a.shard_index, a.shard_count, a.limit))
    pending = {}; exhausted = False; completed = resumed = payload_bytes = 0
    with Path(a.report).open('x') as report, cf.ThreadPoolExecutor(a.io_workers) as downloads, cf.ThreadPoolExecutor(a.workers) as compute_pool, cf.ThreadPoolExecutor(a.io_workers) as uploads:
        while pending or not exhausted:
            while not exhausted and len(pending) < 2*a.workers:
                try:
                    row = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                pending[downloads.submit(download, row)] = 'download'
            if not pending:
                break
            done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for future in done:
                stage = pending.pop(future)
                result = future.result()
                if stage == 'download':
                    pending[compute_pool.submit(compute, result)] = 'compute'
                elif stage == 'compute':
                    pending[uploads.submit(publish, result)] = 'upload'
                else:
                    report.write(json.dumps(result)+'\n'); report.flush()
                    completed += 1; resumed += result['resumed']; payload_bytes += result['payload_bytes']
    elapsed = time.monotonic()-started
    print(json.dumps({'samples':completed,'resumed':resumed,'seconds':elapsed,
                      'samples_per_second':completed/elapsed,'payload_bytes':payload_bytes,
                      'workers':a.workers,'io_workers':a.io_workers,'shard_index':a.shard_index}))


if __name__ == '__main__':
    main()
