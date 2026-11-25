"""Repackage the frozen eight-case Validation with clarified Prompt and unchanged MP4s.

This derivative verifies inherited sealed media; it does not rerender Raw or
claim a fresh full-source preflight. Outputs are create-only and resumable.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

PARENT_COMMIT = '81a9c705009b4e19477e4b2ca400a3d06c3bb9fa'
PARENT_EVIDENCE_SHA256 = '7fdd4d1d424c243a29af26692bb1a32bbdd1f210c6fad00ade15a606bc71ae6f'
PARENT_DIGEST = 'd8972090cdbceff7d67da52a7cbe0d510c305f1cb19120c60a5b1c2bf39ed39e'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Not a regular file: {path.name}')
    return path.read_bytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent-evidence', type=Path, required=True)
    p.add_argument('--parent-output', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--contract-repository', type=Path, required=True)
    args = p.parse_args()
    task = Path(__file__).resolve().parents[1]
    repo = Path(subprocess.check_output(['git', '-C', str(task), 'rev-parse', '--show-toplevel'], text=True).strip())
    rel = task.relative_to(repo).as_posix()
    def git(*command):
        return subprocess.check_output(['git', '-C', str(repo), *command])
    if git('status', '--porcelain', '--untracked-files=all').strip():
        raise ValueError('Producing checkout must be clean')
    commit = git('rev-parse', 'HEAD').decode().strip()
    parent_bytes = regular(args.parent_evidence)
    if sha(parent_bytes) != PARENT_EVIDENCE_SHA256:
        raise ValueError('Parent evidence bytes differ from frozen review')
    parent = json.loads(parent_bytes)
    if parent['evidence_digest'] != PARENT_DIGEST:
        raise ValueError('Parent evidence digest differs')
    current = runpy.run_path(str(task / 'src/pipeline/config.py'))
    old = {}
    exec(compile(git('show', PARENT_COMMIT + ':' + rel + '/src/pipeline/config.py'), '<frozen-parent-config>', 'exec'), old)
    changed = {k for k in old.keys() | current.keys() if k.isupper() and old.get(k) != current.get(k)}
    if changed != {'PROMPT', 'PIPELINE_VERSION', 'RENDER_CONTRACT_VERSION'}:
        raise ValueError('Change exceeds Prompt/version contract')
    for name in ('rendering.py', 'generation.py', 'contracts.py'):
        path = 'src/pipeline/' + name
        if regular(task / path) != git('show', PARENT_COMMIT + ':' + rel + '/' + path):
            raise ValueError('Media/metadata implementation changed: ' + path)
    spec = importlib.util.spec_from_file_location('trusted_metadata', args.contract_repository / 'reference/metadata_contract/core/base.py')
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    planned = []
    for sample in parent['samples']:
        sid = sample['sample_id']
        if '/' in sid or sid in ('.', '..'):
            raise ValueError('Invalid sample path')
        source = args.parent_output / sid
        if source.is_symlink() or set(x.name for x in source.iterdir()) != set(sample['files']):
            raise ValueError('Parent sample file set differs')
        payload = {}
        for name, facts in sample['files'].items():
            data = regular(source / name)
            if len(data) != facts['bytes'] or sha(data) != facts['sha256']:
                raise ValueError('Parent payload hash mismatch: ' + sid + '/' + name)
            payload[name] = data
        metadata = json.loads(payload['metadata.json'])
        validator.validate_metadata(metadata, sample_id=sid, expected_commit=PARENT_COMMIT, require_1_2=True)
        before = copy.deepcopy(metadata)
        metadata['pipeline']['commit'] = commit
        metadata['pipeline']['version'] = current['PIPELINE_VERSION']
        validator.validate_metadata(metadata, sample_id=sid, expected_commit=commit, require_1_2=True)
        assert metadata['identity'] == before['identity']
        payload['metadata.json'] = (json.dumps(metadata, indent=2, ensure_ascii=False) + '\n').encode()
        payload['prompt.txt'] = (current['PROMPT'] + '\n').encode()
        for name, data in sorted(payload.items()):
            target = args.output_root / sid / name
            if target.parent.is_symlink() or args.output_root.is_symlink():
                raise ValueError('Symlink output directory')
            if target.exists() or target.is_symlink():
                if regular(target) != data:
                    raise ValueError('Conflicting output; refusing overwrite: ' + sid + '/' + name)
            planned.append((target, data))
    written = skipped = 0
    inventory = []
    for target, data in planned:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix='.rebind-', dir=target.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temp, target)
                written += 1
            except FileExistsError:
                if regular(target) != data:
                    raise ValueError('Concurrent output conflict')
                skipped += 1
        finally:
            os.unlink(temp)
        inventory.append({'relative_key': target.relative_to(args.output_root).as_posix(), 'bytes': len(data), 'sha256': sha(data)})
    print(json.dumps({'status': 'PASS', 'operation': 'prompt-only-derivative', 'fresh_render_performed': False,
                      'parent_evidence_digest': PARENT_DIGEST, 'parent_evidence_sha256': PARENT_EVIDENCE_SHA256,
                      'producing_commit': commit, 'media_byte_identical_count': 16,
                      'files_written': written, 'files_skipped': skipped, 'inventory': inventory}, indent=2))


if __name__ == '__main__':
    main()
