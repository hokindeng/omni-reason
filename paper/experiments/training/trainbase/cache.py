"""r6 accounting + persistent read connection + one validated payload per hit.

The original cache owns eviction and locking. Deserialization happens after
the immutable bytes snapshot has left the object lock. No model math changes.
"""
import io
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from .common import OPTIMIZED, bootstrap

bootstrap()
os.environ['CACHE_R6_BASE'] = str(OPTIMIZED/'connector_object_cache.py')
import optimized_cache as r6


class SharedObjectCache(r6.SharedObjectCache):
    def __init__(self, *args, **kwargs):
        self._readers = threading.local()
        super().__init__(*args, **kwargs)

    def _get(self, key):
        # Each trainer process/thread owns its connection. Autocommit prevents
        # holding an old WAL snapshot while the prefetcher publishes new data.
        state = self._readers
        if getattr(state, 'pid', None) != os.getpid():
            if getattr(state, 'db', None) is not None:
                state.db.close()
            state.db = sqlite3.connect((self.root/'cache.sqlite').resolve().as_uri()+'?mode=ro',
                                      uri=True, isolation_level=None, timeout=60)
            state.pid = os.getpid()
            self.counts['read_connections'] += 1
        row = state.db.execute('SELECT metadata,bytes,touched FROM objects WHERE key=?', (key,)).fetchone()
        if row is None:
            return None
        now = time.time()
        if row[1] > 0 and now >= row[2]+r6.TOUCH_SECONDS:
            with self._db() as db:
                db.execute('UPDATE objects SET touched=? WHERE key=? AND touched<=?',
                           (now, key, now-r6.TOUCH_SECONDS))
            self.counts['touch_updates'] += 1
        return json.loads(row[0])

    def _connector_bytes(self, client, spec, **args):
        key = 'remote-'+spec['sha256']
        with r6.file_lock(self._lock_path(key)):
            meta = self._get(key)
            # Bind derived bytes to this source SHA and size before trusting
            # their own full SHA. Do not re-read the compressed original.
            if meta and meta.get('raw_sha256') == spec['sha256'] and meta.get('source_bytes') == spec['bytes']:
                if meta.get('mode') == 'expanded':
                    ready = self._read_checked(meta, 'expanded_file', meta['expanded_sha256'], meta['expanded_bytes'])
                elif meta.get('mode') == 'stored':
                    ready = self._read_checked(meta, 'raw_file', spec['sha256'], spec['bytes'])
                else:
                    ready = None
                if ready is not None:
                    self.counts['single_payload_hits'] += 1
                    return ready, 'nvme'
            raw = self._read_checked(meta, 'raw_file', spec['sha256'], spec['bytes'])
            origin = 'nvme'
            if raw is None:
                started = time.monotonic()
                obj = client.get_object(**args)
                self.counts['physical_gets'] += 1
                try:
                    if obj['ContentLength'] != spec['bytes']:
                        raise ValueError('Connector source size mismatch')
                    raw = obj['Body'].read(spec['bytes']+1)
                finally:
                    obj['Body'].close()
                if len(raw) != spec['bytes'] or r6.sha(raw) != spec['sha256']:
                    raise ValueError('Connector source SHA mismatch')
                self.counts['download_seconds'] += time.monotonic()-started
                self.counts['download_bytes'] += len(raw)
                origin = 's3'
            # Cold path retains the pinned preparation and accounting logic.
            ready, _, _ = self._prepare_remote_locked(raw, spec)
        return ready, origin

    def load_connector(self, client, spec, **args):
        import torch
        ready, origin = self._connector_bytes(client, spec, **args)
        return torch.load(io.BytesIO(ready), map_location='cpu', weights_only=True), origin

    def load_local(self, path, **kwargs):
        import torch
        path = Path(path).resolve()
        key = self.local_key(path)
        with r6.file_lock(self._lock_path(key)):
            before = r6.identity(path)
            meta = self._get(key)
            if meta and meta.get('source_identity') != before:
                raise ValueError(f'Pinned local source changed: {path}')
            ready = None
            if meta and meta.get('mode') == 'expanded':
                ready = self._read_checked(meta, 'expanded_file', meta['expanded_sha256'], meta['expanded_bytes'])
            if ready is None:
                # Stored original: one read; compressed cold path uses r1.
                if meta and meta.get('mode') == 'stored':
                    ready = path.read_bytes()
                else:
                    receipt = self._prepare_local_locked(path)
                    ready = Path(receipt['ready_path']).read_bytes()
            if r6.identity(path) != before:
                raise ValueError(f'Local source changed during read: {path}')
        return torch.load(io.BytesIO(ready), **kwargs)


def install(root, max_bytes=192*2**30, min_free_bytes=220*2**30):
    import connector_object_cache
    cache = SharedObjectCache(root, max_bytes, min_free_bytes)
    connector_object_cache.cache = cache
    connector_object_cache.SharedObjectCache = SharedObjectCache
    return cache
