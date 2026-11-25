"""Extract verified release TAR shards into a new directory.

SPDX-License-Identifier: Apache-2.0
Download and SHA-256-verify shards with `python3 toolkit/run.py fetch` before extracting.
"""
from pathlib import Path, PurePosixPath
import argparse
import json
import shutil
import tarfile


def member_path(member):
    name = member.name
    rel = PurePosixPath(name)
    if not name or '\\' in name or rel.is_absolute() or '..' in rel.parts:
        raise ValueError('Unsafe archive member path')
    if not rel.parts or not (member.isfile() or member.isdir()):
        raise ValueError('Only regular files and directories are supported')
    return rel


def extract(source, output):
    source, output = Path(source), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError('Choose a new output directory')
    if any(p.is_symlink() for p in [output.parent, *output.parents]):
        raise ValueError('Output ancestors must not be symlinks')
    archives = sorted(source.rglob('*.tar')) if source.is_dir() else [source]
    if not archives or any(not p.is_file() or p.is_symlink() for p in archives):
        raise ValueError('Supply a TAR file or a directory containing TAR shards')
    files, directories, identities = {}, set(), {}
    for archive in archives:
        stat = archive.stat(); identities[archive] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
        with tarfile.open(archive, 'r:*') as tar:
            for member in tar:
                rel = member_path(member)
                if member.isdir():
                    directories.add(rel)
                else:
                    if rel in files:
                        raise ValueError('Duplicate file across archives: ' + str(rel))
                    files[rel] = member.size
                directories.update(p for p in rel.parents if p.parts)
    if set(files) & directories:
        raise ValueError('Conflicting file and directory paths')
    output.mkdir(parents=True, exist_ok=False)
    written = set()
    for archive in archives:
        stat = archive.stat()
        if identities[archive] != (stat.st_size, stat.st_mtime_ns, stat.st_ino):
            raise ValueError('Archive changed after validation')
        with tarfile.open(archive, 'r:*') as tar:
            for member in tar:
                rel = member_path(member); target = output.joinpath(*rel.parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if rel in written or files.get(rel) != member.size:
                    raise ValueError('Archive member changed after validation')
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.resolve().is_relative_to(output.resolve()):
                    raise ValueError('Output path escapes destination')
                with tar.extractfile(member) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst, length=1024*1024)
                if target.stat().st_size != member.size:
                    raise ValueError('Extracted size mismatch')
                written.add(rel)
    if written != set(files):
        raise ValueError('Incomplete archive extraction')
    return {'status':'PASS', 'archives':len(archives), 'files':len(files),
            'bytes':sum(files.values()), 'output':str(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(extract(args.source, args.output), indent=2))
    except (ValueError, OSError, tarfile.TarError) as exc:
        parser.exit(1, str(exc) + '\n')
