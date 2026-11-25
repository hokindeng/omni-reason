"""Canonical, clean-commit, create-only local sample IO. No cloud APIs."""
import hashlib
import json
import subprocess
from pathlib import Path

from .metadata import validate_sample_directory


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def clean_commit(repo):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    if git('status', '--porcelain', '--untracked-files=all'):
        raise ValueError('Generation requires a clean exact commit; commit task changes first')
    return git('rev-parse', 'HEAD')


def dump(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def verify_existing(path, commit, candidate, selection_sha, ledger_sha, prompt):
    validate_sample_directory(path, expected_commit=commit)
    meta = json.loads((path / 'metadata.json').read_text())
    opt = meta['optional']
    if (opt['candidate'] != candidate or opt['selection_sha256'] != selection_sha
            or opt['source_ledger_sha256'] != ledger_sha):
        raise ValueError('Existing sample selection or source identity drift')
    if (path / 'prompt.txt').read_text() != prompt + '\n':
        raise ValueError('Existing Prompt drift')
    for name, expected in opt['payload_sha256'].items():
        if digest(path / name) != expected:
            raise ValueError('Existing payload changed: ' + name)
    return meta
