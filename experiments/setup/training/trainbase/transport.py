"""Bounded create-only S3 transfer. Inert import; no credential or device access.

Four file workers share eight network workers. Range bytes are hashed IN ORDER,
never by concatenating chunk digests. Maximum completed buffers: file_workers *
network_workers * part_size, plus at most network_workers upload buffers.
This module produces cloud verification only; it cannot acknowledge training.
"""
import base64
import concurrent.futures as cf
import contextlib
import hashlib
import json
import os
from pathlib import Path
import stat
import threading
import time


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(path):
    p = Path(path)
    s = p.lstat()
    if p.resolve() != p or not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
        raise RuntimeError('Noncanonical or unsafe source file')
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def error_code(exc):
    return str(getattr(exc, 'response', {}).get('Error', {}).get('Code', ''))


def transient(exc):
    return error_code(exc) in {'RequestTimeout', 'SlowDown', 'InternalError',
                              'ServiceUnavailable', '500', '503'} or type(exc).__name__ in {
        'EndpointConnectionError', 'ReadTimeoutError', 'ConnectionClosedError',
        'ConnectTimeoutError', 'IncompleteReadError'}


class ParallelArchive:
    def __init__(self, s3, bucket, prefix, network_workers=8, file_workers=4,
                 part_size=32*1024**2, multipart_at=64*1024**2,
                 progress=None, retry_delays=(2, 8)):
        if not bucket or not prefix.endswith('/') or prefix.startswith('/') or '..' in prefix.split('/'):
            raise ValueError('An explicit bucket and relative prefix ending in / are required')
        assert 1 <= network_workers <= 8 and 1 <= file_workers <= 4
        assert 5*1024**2 <= part_size <= 64*1024**2
        self.s3, self.bucket, self.prefix = s3, bucket, prefix
        self.network_workers, self.file_workers = network_workers, file_workers
        self.part_size, self.multipart_at = part_size, multipart_at
        self.progress, self.retry_delays = progress, retry_delays
        self.pool = cf.ThreadPoolExecutor(network_workers)
        self.mutex = threading.Lock()
        self.file_slots = threading.BoundedSemaphore(file_workers)
        self.counters = dict(upload_bytes=0, readback_bytes=0, retries=0,
                             objects_verified=0, started=time.time())
        # Idempotent single header before signing, including older botocore.
        def condition(params, **kwargs):
            params['headers']['If-None-Match'] = '*'
        for op in ('PutObject', 'CompleteMultipartUpload'):
            s3.meta.events.register('before-call.s3.'+op, condition,
                                   unique_id='parallel-archive-create-only-v1-'+op)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def record(self, phase, key, **delta):
        with self.mutex:
            for name, value in delta.items():
                self.counters[name] += value
            event = dict(self.counters, phase=phase, key=key, time=time.time())
            if self.progress:
                self.progress(event)

    def scoped(self, key):
        if not key.startswith(self.prefix) or key == self.prefix:
            raise ValueError('Out-of-scope archive key')

    def head(self, key):
        self.scoped(key)
        try:
            return self.s3.head_object(Bucket=self.bucket, Key=key, ChecksumMode='ENABLED')
        except Exception as exc:
            if error_code(exc) in ('404', 'NoSuchKey', 'NotFound'):
                return None
            raise

    def retry(self, fn, key):
        for attempt in range(len(self.retry_delays)+1):
            try:
                return fn()
            except Exception as exc:
                if not transient(exc) or attempt == len(self.retry_delays):
                    raise
                self.record('transport_retry', key, retries=1)
                time.sleep(self.retry_delays[attempt])

    def ordered(self, fn, items):
        """Sliding window with bounded outstanding futures; consumed in order."""
        source = iter(items)
        pending = []
        try:
            for _ in range(self.network_workers):
                item = next(source, None)
                if item is None:
                    break
                pending.append(self.pool.submit(fn, item))
            while pending:
                future = pending.pop(0)
                result = future.result()
                yield result
                item = next(source, None)
                if item is not None:
                    pending.append(self.pool.submit(fn, item))
        finally:
            for future in pending:
                future.cancel()
            for future in pending:
                with contextlib.suppress(Exception):
                    future.result()

    def verify(self, key, size, sha):
        with self.file_slots:
            return self._verify(key, size, sha)

    def _verify(self, key, size, sha):
        head = self.head(key)
        if not head or head['ContentLength'] != size:
            raise RuntimeError('S3 missing/size mismatch: '+key)
        args = dict(Bucket=self.bucket, Key=key, IfMatch=head['ETag'])
        if head.get('VersionId'):
            args['VersionId'] = head['VersionId']
        def get_span(span):
            start, end = span
            def once():
                r = self.s3.get_object(**args, Range=f'bytes={start}-{end}')
                try:
                    expected = end-start+1
                    if (r.get('ContentRange') != f'bytes {start}-{end}/{size}' or
                        r.get('ContentLength') != expected or
                        r.get('ETag') != head['ETag'] or
                        r.get('VersionId') != head.get('VersionId')):
                        raise RuntimeError('Range identity or geometry mismatch')
                    data = r['Body'].read(expected+1)
                    if len(data) != expected:
                        raise RuntimeError('Truncated Range body')
                finally:
                    r['Body'].close()
                self.record('readback', key, readback_bytes=len(data))
                return data
            return self.retry(once, key)
        digest = hashlib.sha256()
        count = 0
        spans = [(start, min(size-1, start+self.part_size-1))
                 for start in range(0, size, self.part_size)]
        if not spans:
            response = self.s3.get_object(**args)
            try:
                if response['Body'].read(1):
                    raise RuntimeError('Nonempty zero-size object')
            finally:
                response['Body'].close()
        else:
            for data in self.ordered(get_span, spans):
                digest.update(data)
                count += len(data)
        if count != size or digest.hexdigest() != sha:
            raise RuntimeError('Full ordered readback SHA mismatch: '+key)
        # Versioned GET may have read an old version consistently; the current
        # key must ALSO still identify that exact version after the readback.
        final = self.head(key)
        if not final or any(final.get(k) != head.get(k) for k in ('ETag','VersionId','ContentLength')):
            raise RuntimeError('S3 object changed during full readback')
        return dict(key=key, bytes=size, sha256=sha,
                    version_id=head.get('VersionId'), etag=head['ETag'])

    def file(self, path, key):
        with self.file_slots:
            return self._file(Path(path), key)

    def _file(self, path, key):
        self.scoped(key)
        before = identity(path)
        size, sha = before[2], sha_file(path)
        if identity(path) != before:
            raise RuntimeError('Source changed during hashing')
        self.record('hashed', key)
        if self.head(key) is None:
            if size <= self.multipart_at:
                checksum = base64.b64encode(bytes.fromhex(sha)).decode()
                def put():
                    with path.open('rb') as f:
                        self.s3.put_object(Bucket=self.bucket, Key=key, Body=f,
                                           ChecksumSHA256=checksum)
                try:
                    # Use the common network pool, also bounding small PUTs.
                    self.pool.submit(self.retry, put, key).result()
                except Exception as exc:
                    if error_code(exc) not in ('412','PreconditionFailed'):
                        raise
                self.record('upload', key, upload_bytes=size)
            else:
                upload = self.s3.create_multipart_upload(Bucket=self.bucket, Key=key,
                           ChecksumAlgorithm='SHA256')['UploadId']
                complete = False
                def part(number):
                    start = (number-1)*self.part_size
                    with path.open('rb') as f:
                        f.seek(start)
                        data = f.read(min(self.part_size, size-start))
                    if len(data) != min(self.part_size, size-start):
                        raise RuntimeError('Short local multipart source')
                    checksum = base64.b64encode(hashlib.sha256(data).digest()).decode()
                    def send():
                        r = self.s3.upload_part(Bucket=self.bucket, Key=key, UploadId=upload,
                              PartNumber=number, Body=data, ChecksumSHA256=checksum)
                        if r.get('ChecksumSHA256') != checksum:
                            raise RuntimeError('Multipart server checksum mismatch')
                        return dict(PartNumber=number, ETag=r['ETag'], ChecksumSHA256=checksum)
                    result = self.retry(send, key)
                    self.record('upload', key, upload_bytes=len(data))
                    return result
                try:
                    n = (size+self.part_size-1)//self.part_size
                    if n > 10000:
                        raise RuntimeError('Multipart limit exceeded')
                    parts = list(self.ordered(part, range(1, n+1)))
                    if identity(path) != before:
                        raise RuntimeError('Source changed before multipart publication')
                    try:
                        self.s3.complete_multipart_upload(Bucket=self.bucket, Key=key,
                            UploadId=upload, MultipartUpload={'Parts':parts})
                        complete = True
                    except Exception as exc:
                        if error_code(exc) not in ('412', 'PreconditionFailed'):
                            raise
                finally:
                    if not complete:
                        # Only this invocation's unpublished multipart upload.
                        # Existing keys, versions and source files are never deleted.
                        with contextlib.suppress(Exception):
                            self.s3.abort_multipart_upload(Bucket=self.bucket, Key=key, UploadId=upload)
        result = self._verify(key, size, sha)
        if identity(path) != before:
            raise RuntimeError('Local object changed during archive')
        self.record('verified', key, objects_verified=1)
        return result

    def files(self, entries):
        with cf.ThreadPoolExecutor(self.file_workers) as pool:
            return list(pool.map(lambda x: self.file(*x), entries))
