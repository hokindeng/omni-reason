"""Version-bound source cache and create-only sample publication."""
import hashlib
import json
from pathlib import Path
import re
import shutil

import boto3
from botocore.exceptions import ClientError

from . import config
from .intphys_source import verify_archive


def client():
    s3 = boto3.client('s3', region_name='us-east-2')
    if s3.get_bucket_versioning(Bucket='__OMNI_TV2V_BUCKET__').get('Status') != 'Enabled':
        raise ValueError('versioned source/output storage required')
    return s3


def output_prefix(uri):
    stem = config.TASK_ID + '_' + config.TASK_NAME
    allowed_validation = r's3://__OMNI_TV2V_BUCKET__/validation/' + re.escape(stem) + r'/runs/[0-9a-f]{64}/gate-b/'
    canonical_final = 's3://__OMNI_TV2V_BUCKET__/final/taxonomy/' + stem + '/'
    if not re.fullmatch(allowed_validation, uri) and uri != canonical_final:
        raise ValueError('output must be exact run-scoped Gate B Validation or canonical Final')
    return uri.removeprefix('s3://__OMNI_TV2V_BUCKET__/')


def fetch_source(source, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / source['archive']
    if path.is_symlink():
        raise ValueError('source cache must not be a symlink')
    if not path.exists():
        if any(p.name != source['archive'] and p.is_file() for p in directory.glob('train.*.tar.gz')):
            raise ValueError('release verified previous archive before downloading another physical shard')
        partial = path.with_suffix(path.suffix + '.partial')
        if partial.is_symlink():
            raise ValueError('source resume cache must not be a symlink')
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > source['bytes']:
            raise ValueError('source resume file exceeds expected archive bytes')
        if shutil.disk_usage(directory).free < source['bytes'] - offset + 2 * 1024**3:
            raise ValueError('insufficient cache capacity for one source archive and bounded buffers')
        if offset < source['bytes']:
            s3 = client()
            response = s3.get_object(Bucket='__OMNI_TV2V_BUCKET__', Key=source['uri'].removeprefix('s3://__OMNI_TV2V_BUCKET__/'),
                                     VersionId=source['version_id'], Range=f'bytes={offset}-')
            with partial.open('ab') as stream:
                for chunk in iter(lambda: response['Body'].read(8 * 1024 * 1024), b''):
                    stream.write(chunk)
            response['Body'].close()
        # Verify using the publisher archive identity before exposing the final cache name.
        if partial.stat().st_size != source['bytes']:
            raise ValueError('incomplete source cache download')
        h = hashlib.sha256()
        with partial.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        if h.hexdigest() != source['sha256']:
            raise ValueError('resumed Raw source SHA mismatch')
        partial.rename(path)
    observed = verify_archive(path)
    if any(observed[key] != source[key] for key in observed):
        raise ValueError('source cache differs from frozen versioned inventory')
    return path


def publish(directory, receipt, uri):
    prefix = output_prefix(uri) + receipt['sample_id'] + '/'
    s3 = client()
    current = {item['Key'] for page in s3.get_paginator('list_objects_v2').paginate(
        Bucket='__OMNI_TV2V_BUCKET__', Prefix=prefix) for item in page.get('Contents', [])}
    if current - {prefix + name for name in config.FILES}:
        raise ValueError('unexpected existing objects in sample destination')
    records = []
    writes = 0
    for name in config.FILES:
        key = prefix + name
        expected = receipt['files'][name]
        try:
            head = s3.head_object(Bucket='__OMNI_TV2V_BUCKET__', Key=key)
        except ClientError as error:
            if error.response['ResponseMetadata']['HTTPStatusCode'] != 404:
                raise
            head = None
        if head is None:
            if directory is None:
                return None  # Incomplete remote sample must resume from checked local bytes.
            path = directory / name
            body = path.read_bytes()
            if len(body) != expected['bytes'] or hashlib.sha256(body).hexdigest() != expected['sha256']:
                raise ValueError('local publication bytes differ from QC')
            s3.put_object(Bucket='__OMNI_TV2V_BUCKET__', Key=key, Body=body, IfNoneMatch='*',
                ServerSideEncryption='AES256', Metadata={'sha256': expected['sha256']},
                ContentType='video/mp4' if name.endswith('.mp4') else
                ('application/json' if name.endswith('.json') else 'text/plain; charset=utf-8'),
                Tagging='Owner=task-owner&Task=Task_521')
            writes += 1
            head = s3.head_object(Bucket='__OMNI_TV2V_BUCKET__', Key=key)
        version = head.get('VersionId')
        if not version or version == 'null' or head.get('ServerSideEncryption') != 'AES256':
            raise ValueError('unversioned or unencrypted sample output')
        response = s3.get_object(Bucket='__OMNI_TV2V_BUCKET__', Key=key, VersionId=version)
        h = hashlib.sha256()
        count = 0
        for chunk in iter(lambda: response['Body'].read(1024 * 1024), b''):
            h.update(chunk)
            count += len(chunk)
        response['Body'].close()
        if count != expected['bytes'] or h.hexdigest() != expected['sha256']:
            raise ValueError('versioned sample readback differs from QC receipt')
        records.append({'key': key, 'version_id': version, 'bytes': count, 'sha256': h.hexdigest()})
    return {'sample_id': receipt['sample_id'], 's3_writes': writes, 'objects': records}
