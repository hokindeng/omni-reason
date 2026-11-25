"""Exact-version private Raw resolver; no ambient URLs or unsigned source fallbacks."""
from __future__ import annotations
import json
import re
import tempfile
from pathlib import Path
import boto3
from core.media import sha256
from .config import RAW_PREFIX


class Sources:
    def __init__(self, cache: Path):
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.s3 = boto3.client('s3', region_name='us-east-2')

    def fetch(self, ref: dict) -> Path:
        if (set(ref) != {'key', 'version_id', 'sha256', 'bytes'} or
                not ref['key'].startswith(RAW_PREFIX) or '..' in Path(ref['key']).parts or
                not re.fullmatch('[0-9a-f]{64}', ref['sha256']) or
                not isinstance(ref['bytes'], int) or ref['bytes'] <= 0 or
                not ref['version_id'] or ref['version_id'] == 'null'):
            raise ValueError('Invalid immutable Raw reference')
        dest = self.cache / ref['sha256']
        if dest.exists():
            if dest.is_symlink() or dest.stat().st_size != ref['bytes'] or sha256(dest) != ref['sha256']:
                raise ValueError('Source cache identity mismatch')
            return dest
        response = self.s3.get_object(Bucket='__OMNI_TV2V_BUCKET__', Key=ref['key'], VersionId=ref['version_id'])
        if response.get('VersionId') != ref['version_id']:
            response['Body'].close()
            raise ValueError('Raw version mismatch')
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as stream:
                temporary = Path(stream.name)
                for chunk in response['Body'].iter_chunks(chunk_size=4*1024*1024):
                    stream.write(chunk)
            if temporary.stat().st_size != ref['bytes'] or sha256(temporary) != ref['sha256']:
                raise ValueError('Raw readback hash mismatch')
            # Caller holds one generation lock; publication never replaces a cache entry.
            if dest.exists():
                raise FileExistsError(dest)
            temporary.rename(dest)
        finally:
            response['Body'].close()
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return dest

    def index(self, ref: dict) -> dict:
        value = json.loads(self.fetch(ref).read_text(encoding='utf-8'))
        if value['schema_version'] != 'task531-candidates/1' or value['count'] != len(value['candidates']):
            raise ValueError('Invalid frozen index')
        ids = [x['sample_id'] for x in value['candidates']]
        if ids != sorted(set(ids)) or not ids:
            raise ValueError('Candidate order or identity invalid')
        return value
