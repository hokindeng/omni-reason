#!/usr/bin/env python3
"""Download selected Final samples by immutable S3 object version.

Install boto3, obtain the requested data access, and download a task manifest.
Preview: python tools/fetch_final.py --manifest manifest.json --output data --limit 5
Download: add --execute. No checkpoint or encoded training payload is involved.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    hashed = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 << 20), b''):
            hashed.update(block)
    return hashed.hexdigest()


def safe_path(root, relative):
    name = PurePosixPath(relative)
    if not relative or name.is_absolute() or '..' in name.parts or '\\' in relative:
        raise ValueError('Unsafe relative path')
    root = Path(root).absolute()
    target = root.joinpath(*name.parts)
    for parent in (root, *target.parents, target):
        if parent.is_symlink():
            raise ValueError('Symlinks are not accepted')
    if not target.is_relative_to(root):
        raise ValueError('Path leaves output directory')
    return target


def read_index(manifest_path, entry, manifest, client):
    path = safe_path(manifest_path.parent, entry['path'])
    if path.exists():
        raw = path.read_bytes()
    else:
        uri = manifest['index_uri'].rstrip('/') + '/' + entry['path']
        bucket, key = uri.removeprefix('s3://').split('/', 1)
        raw = client.get_object(Bucket=bucket, Key=key)['Body'].read()
    if len(raw) != entry['bytes'] or digest(raw) != entry['sha256']:
        raise ValueError('Index identity mismatch')
    return gzip.decompress(raw).splitlines()


def run(manifest_path, output, limit, execute=False, profile=None, client=None):
    if limit < 1:
        raise ValueError('A positive, explicit sample limit is required')
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest['schema'] != 'omni-final-task/1':
        raise ValueError('Unsupported task manifest')
    if client is None:
        import boto3
        client = boto3.Session(profile_name=profile).client('s3')
    overlays = {}
    if manifest.get('metadata_overlay'):
        for line in read_index(manifest_path, manifest['metadata_overlay'], manifest, client):
            row = json.loads(line)
            overlays[row['path']] = row
    receipts = []; count = 0; byte_count = 0; first_sample = None
    for part in manifest['parts']:
        for line in read_index(manifest_path, part, manifest, client):
            record = json.loads(line)
            directory = record['path']
            safe_path(output, directory)
            if first_sample is None:
                first_sample = str(safe_path(output, directory))
            for filename, source in record['files'].items():
                relative = directory + '/' + filename
                target = safe_path(output, relative)
                version = source.get('version_id')
                if not version or version == 'null':
                    raise ValueError('An immutable object version is required')
                if source['bytes'] < 0:
                    raise ValueError('Invalid source size')
                byte_count += source['bytes']
                if not execute:
                    continue
                receipt_path = safe_path(output, '.omni-receipts/' + digest(relative.encode()) + '.json')
                identity = {'bucket': manifest['source']['bucket'], 'key': manifest['source']['prefix'] + relative,
                            'version_id': version, 'source_bytes': source['bytes'], 'etag': source['etag']}
                if target.exists():
                    old = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
                    if old.get('source') != identity or old.get('sha256') != file_digest(target):
                        raise ValueError('Existing file is unverified or differs; preserving it')
                    receipts.append(old)
                    continue
                response = client.get_object(Bucket=identity['bucket'], Key=identity['key'], VersionId=version)
                if response.get('VersionId') != version or response['ContentLength'] != source['bytes'] or response['ETag'].strip('"') != source['etag']:
                    raise ValueError('Object version, size or ETag mismatch')
                overlay = overlays.get(directory) if filename == 'metadata.json' else None
                original_sha = None
                if overlay:
                    raw = response['Body'].read()
                    original_sha = digest(raw)
                    replacement = overlay['content'].encode('utf-8')
                    if len(raw) != source['bytes'] or original_sha != overlay['original_sha256'] or digest(replacement) != overlay['sha256']:
                        raise ValueError('Metadata overlay identity mismatch')
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = safe_path(output, '.omni-partials/' + digest(relative.encode()))
                partial.parent.mkdir(parents=True, exist_ok=True)
                hashed = hashlib.sha256(); size = 0
                with partial.open('xb') as handle:
                    blocks = [replacement] if overlay else response['Body'].iter_chunks(4 << 20)
                    for block in blocks:
                        handle.write(block); hashed.update(block); size += len(block)
                    handle.flush(); os.fsync(handle.fileno())
                if not overlay and size != source['bytes']:
                    raise ValueError('Truncated source object')
                os.link(partial, target)  # create-only, including concurrent writers
                result = {'source': identity, 'path': relative, 'sha256': hashed.hexdigest(), 'bytes': size,
                          'original_sha256': original_sha or hashed.hexdigest(), 'metadata_overlay_applied': bool(overlay)}
                receipt_path.parent.mkdir(parents=True, exist_ok=True)
                with receipt_path.open('x') as handle:
                    json.dump(result, handle, indent=2); handle.write('\n')
                receipts.append(result)
            count += 1
            if count >= limit:
                break
        if count >= limit:
            break
    return {'task_key': manifest['task_key'], 'samples': count, 'source_asset_bytes': byte_count,
            'first_sample': first_sample,
            'downloaded_or_verified_files': len(receipts), 'mode': 'download' if execute else 'preview',
            'verification': 'exact VersionId, size and ETag; local SHA256 recorded, never invented upstream',
            'output': str(Path(output).absolute())}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, required=True)
    parser.add_argument('--profile')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.output, args.limit, args.execute, args.profile), indent=2))
