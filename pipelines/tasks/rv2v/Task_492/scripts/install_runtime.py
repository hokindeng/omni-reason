#!/usr/bin/env python3
"""Install the pinned worker runtime outside the checkout; never handle credentials."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import venv

ROOT = Path(__file__).resolve().parents[1]


def verified_download(url, expected):
    with urllib.request.urlopen(url, timeout=120) as response:
        body = response.read()
    if hashlib.sha256(body).hexdigest() != expected:
        raise ValueError('runtime distribution hash mismatch')
    return body


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--venv', type=Path, default=Path('/opt/task492-venv'))
    p.add_argument('--tools', type=Path, default=Path('/opt/task492-tools'))
    args = p.parse_args()
    config = json.loads((ROOT / 'runtime.json').read_text())
    if sys.version_info[:3] != (3, 9, 25):
        raise ValueError('start from the documented Python 3.9.25 worker image')
    for directory in (args.venv, args.tools):
        if ROOT in directory.resolve().parents or directory.resolve() == ROOT:
            raise ValueError('runtime must be outside the repository task')
    args.tools.mkdir(parents=True, exist_ok=True)
    if not (args.venv / 'bin/python').exists():
        venv.EnvBuilder(with_pip=False).create(args.venv)
    python = str(args.venv / 'bin/python')
    if subprocess.run([python, '-m', 'pip', '--version'], capture_output=True).returncode:
        bootstrap = args.tools / ('get-pip-' + config['pip_bootstrap']['sha256'] + '.py')
        body = verified_download(config['pip_bootstrap']['url'], config['pip_bootstrap']['sha256'])
        if bootstrap.exists() and bootstrap.read_bytes() != body:
            raise ValueError('runtime bootstrap collision')
        if not bootstrap.exists():
            with bootstrap.open('xb') as f:
                f.write(body)
        subprocess.run([python, str(bootstrap)], check=True)
    subprocess.run([python, '-m', 'pip', 'install', '--only-binary=:all:', '--require-hashes', '-r', str(ROOT / 'requirements.lock')], check=True)
    ffmpeg = config['ffmpeg']
    missing = []
    for name, record in ffmpeg['files'].items():
        dest = args.tools / name
        if dest.exists():
            if hashlib.sha256(dest.read_bytes()).hexdigest() != record['sha256']:
                raise ValueError('runtime file collision: ' + name)
        else:
            missing.append(name)
    if missing:
        source = ffmpeg['source']
        body = verified_download(source['browser_download_url'], source['digest'].split(':', 1)[1])
        if len(body) != source['size']:
            raise ValueError('FFmpeg distribution byte count mismatch')
        with tarfile.open(fileobj=io.BytesIO(body), mode='r:xz') as archive:
            for name in missing:
                members = [m for m in archive.getmembers() if Path(m.name).name == name and m.isfile()]
                if len(members) != 1:
                    raise ValueError('ambiguous FFmpeg package member: ' + name)
                contents = archive.extractfile(members[0]).read()
                record = ffmpeg['files'][name]
                if len(contents) != record['bytes'] or hashlib.sha256(contents).hexdigest() != record['sha256']:
                    raise ValueError('FFmpeg executable identity mismatch')
                with (args.tools / name).open('xb') as f:
                    f.write(contents)
                if name in ('ffmpeg', 'ffprobe'):
                    (args.tools / name).chmod(0o755)
    if shutil.which('git') is None:
        # boto3 is installed in the new venv. Its default chain uses the worker
        # instance role; no workstation credential is transferred.
        spec = config['git']
        rpm = args.tools / ('git-core-' + spec['package']['sha256'] + '.rpm')
        code = """import boto3,hashlib,json,pathlib,sys
x=json.loads(sys.argv[1]);r=x['mirror'];b=boto3.client('s3',region_name='us-east-2').get_object(Bucket=r['bucket'],Key=r['key'],VersionId=r['version_id'])['Body'].read()
assert len(b)==x['package']['bytes'] and hashlib.sha256(b).hexdigest()==x['package']['sha256']
p=pathlib.Path(sys.argv[2])
if p.exists():assert p.read_bytes()==b
else:p.write_bytes(b)
"""
        subprocess.run([python, '-c', code, json.dumps(spec), str(rpm)], check=True)
        subprocess.run(['rpm', '--checksig', str(rpm)], check=True)
        subprocess.run(['rpm', '-i', '--test', str(rpm)], check=True)
        subprocess.run(['rpm', '-i', str(rpm)], check=True)
    subprocess.run(['git', '--version'], check=True)
    subprocess.run([str(args.tools / 'ffmpeg'), '-version'], check=True)
    print('Pinned runtime installed; generation still requires a clean producing checkout and frozen source bindings.')


if __name__ == '__main__':
    main()
