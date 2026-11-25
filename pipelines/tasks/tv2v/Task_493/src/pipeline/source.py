"""Bounded exact-version internal Raw reader; no public-source fallback."""
import collections
import gzip
import hashlib
import json
import os
import re
import threading
import uuid
from pathlib import Path

import boto3
import numcodecs
import numpy as np
from botocore.config import Config

from .config import RAW_PREFIX


class Source:
    def __init__(self, lock_path, cache_dir, cache_gib=12):
        self.lock = json.loads(Path(lock_path).read_text())
        if self.lock.get('status') != 'FROZEN_AFTER_FULL_PIXEL_CENSUS':
            raise ValueError('source lock is not a completed full-census binding')
        self.s3 = boto3.client('s3', region_name='us-east-2', config=Config(
            retries={'max_attempts': 5}, max_pool_connections=16))
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        marker = self.cache / '.task493-cache-v1'
        if not marker.exists():
            if any(self.cache.iterdir()):
                raise ValueError('refusing to adopt a nonempty unrelated cache directory')
            marker.write_text('Task_493 content-addressed ephemeral Raw cache\n')
        self.limit = int(cache_gib * 1024**3)
        if not 1 <= cache_gib <= 24:
            raise ValueError('cache_gib must be between 1 and 24')
        self.mutex = threading.RLock()
        self.decoded = collections.OrderedDict()
        self.attribute_cache = collections.OrderedDict()
        self.downloaded_bytes = 0
        self.downloaded_objects = 0
        self.cache_hits = 0
        self.requested_objects = set()
        self.requested_chunks = set()
        self.decoded_chunk_reads = 0
        manifest = gzip.decompress(self.read(self.lock['raw_manifest']))
        self.objects = {}
        for line in manifest.splitlines():
            row = json.loads(line)
            if row.get('version_id'):
                if row['relative'] in self.objects:
                    raise ValueError('duplicate Raw manifest identity')
                self.objects[row['relative']] = row
        self.candidates = json.loads(gzip.decompress(self.read(self.lock['candidate_index'])))
        ids = [x['sample_id'] for x in self.candidates]
        if (any(not re.fullmatch(r'Task_493_[0-9]{6}', x) for x in ids)
                or len(ids) != len(set(ids)) or ids != sorted(ids)):
            raise ValueError('candidate IDs are not unique and deterministically sorted')

    def read(self, ref):
        key = ref.get('key', ref.get('target_key'))
        version = ref.get('version_id')
        sha = ref['sha256']
        expected_size = ref.get('size', ref.get('bytes'))
        if (not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha)
                or not isinstance(key, str) or not key.startswith(RAW_PREFIX)
                or '..' in key.split('/') or '\\' in key
                or not isinstance(version, str) or not version or version == 'null'):
            raise ValueError('only exact-version Task_493 internal Raw is allowed')
        path = self.cache / (sha + '.bin')
        with self.mutex:
            self.requested_objects.add((key, version))
            if path.is_symlink():
                raise ValueError('cache entry must not be a symlink')
            if path.exists():
                body = path.read_bytes()
                if (hashlib.sha256(body).hexdigest() != sha
                        or (expected_size is not None and len(body) != expected_size)):
                    raise ValueError('local cache checksum mismatch')
                os.utime(path, None)
                self.cache_hits += 1
                return body
            result = self.s3.get_object(Bucket='__OMNI_TV2V_BUCKET__', Key=key, VersionId=version)
            try:
                body = result['Body'].read()
            finally:
                result['Body'].close()
            if result['VersionId'] != version or hashlib.sha256(body).hexdigest() != sha:
                raise ValueError('Raw exact-version readback mismatch')
            if expected_size is not None and len(body) != expected_size:
                raise ValueError('Raw byte count mismatch')
            files = sorted(self.cache.glob('*.bin'), key=lambda p: p.stat().st_mtime_ns)
            if any(p.is_symlink() for p in files):
                raise ValueError('cache contains an unexpected symlink')
            size = sum(p.stat().st_size for p in files)
            for old in files:
                if size + len(body) <= self.limit:
                    break
                old_size = old.stat().st_size
                old.unlink()  # Only this reader's content-addressed ephemeral cache.
                size -= old_size
            if len(body) > self.limit:
                raise ValueError('single source object exceeds the cache budget')
            tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
            with tmp.open('xb') as f:
                f.write(body)
            os.replace(tmp, path)
            self.downloaded_bytes += len(body)
            self.downloaded_objects += 1
            return body

    def object_ref(self, relative):
        row = self.objects[relative]
        return {'key': row['target_key'], 'version_id': row['version_id'],
                'sha256': row['sha256'], 'size': row.get('size', row['source']['size'])}

    def attrs(self, store, year, channel):
        relative = f'{store}/{year}/{channel}/.zattrs'
        ref = self.object_ref(relative)
        with self.mutex:
            sha = ref['sha256']
            if sha not in self.attribute_cache:
                attrs = json.loads(self.read(ref))
                keys = ('T_REC', 'T_OBS', 'QUALITY', 'PIXLUNIT', 'CDELT1',
                        'CDELT2', 'CRPIX1', 'CRPIX2', 'CROTA2', 'WAVELNTH')
                self.attribute_cache[sha] = {k: attrs[k] for k in keys}
                # Four concurrent samples may span four years and four
                # independently versioned channel headers each.
                while len(self.attribute_cache) > 16:
                    self.attribute_cache.popitem(last=False)
            self.attribute_cache.move_to_end(sha)
            return self.attribute_cache[sha]

    def frame(self, store, year, channel, index):
        relative = f'{store}/{year}/{channel}/{index // 15}.0.0'
        with self.mutex:
            self.requested_chunks.add(relative)
            if relative not in self.decoded:
                body = self.read(self.object_ref(relative))
                raw = numcodecs.Blosc().decode(body)
                if len(raw) != 15 * 512 * 512 * 4:
                    raise ValueError('unexpected Zarr decoded chunk shape')
                self.decoded[relative] = np.frombuffer(raw, dtype='<f4').reshape(15, 512, 512)
                self.decoded_chunk_reads += 1
                while len(self.decoded) > 12:
                    self.decoded.popitem(last=False)
            self.decoded.move_to_end(relative)
            return self.decoded[relative][index % 15].copy()

    def metrics(self):
        return {'raw_and_lock_objects_requested': len(self.requested_objects),
                'distinct_pixel_chunks_requested': len(self.requested_chunks),
                'decoded_chunk_reads': self.decoded_chunk_reads,
                'downloaded_objects': self.downloaded_objects,
                'downloaded_bytes': self.downloaded_bytes,
                'verified_disk_cache_hits': self.cache_hits}

    def binding(self, relative):
        row = self.objects[relative]
        return {'relative': relative, 'key': row['target_key'],
                'version_id': row['version_id'], 'sha256': row['sha256'],
                'upstream_etag': row['source']['etag'], 'size': row['source']['size']}
