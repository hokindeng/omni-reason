"""Strict identities and create-only local records."""
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as dest:
        json.dump(value, dest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        dest.write('\n')
        dest.flush()
        os.fsync(dest.fileno())


def verify_file(path, record):
    path = Path(path)
    expected_size = record.get('bytes', record.get('size'))
    if path.is_symlink() or not path.is_file() or path.stat().st_size != expected_size or sha256(path) != record['sha256']:
        raise ValueError('file identity mismatch: ' + str(path))
    return path
