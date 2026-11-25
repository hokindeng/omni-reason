"""Version-pinned, read-only S3 source access and strict paired ZIP loading."""
import hashlib
import io
from pathlib import Path
import re
import zipfile

from .config import ARCHIVES

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def require_ec2():
    path = Path('/sys/devices/virtual/dmi/id/sys_vendor')
    if not path.is_file() or path.read_text().strip() != 'Amazon EC2':
        raise ValueError('Raw media access and generation are restricted to Amazon EC2')

def ensure_archive(raw_dir, name):
    require_ec2()
    row = ARCHIVES[name]
    path = Path(raw_dir) / name
    if path.is_symlink():
        raise ValueError('Source archive must not be a symlink')
    if not path.exists():
        import boto3
        from botocore.config import Config
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix('.zip.part')
        # Exclusive open occurs before network access; a prior partial is preserved.
        with part.open('xb') as dest:
            client = boto3.client('s3', region_name='us-east-2', config=Config(retries={'max_attempts': 8, 'mode': 'standard'}))
            obj = client.get_object(Bucket=row['bucket'], Key=row['key'], VersionId=row['version_id'])
            body = obj['Body']
            try:
                if obj['VersionId'] != row['version_id'] or obj['ContentLength'] != row['bytes']:
                    raise ValueError('S3 source version or byte count mismatch')
                for chunk in iter(lambda: body.read(16 * 1024 * 1024), b''):
                    dest.write(chunk)
            finally:
                body.close()
        if part.stat().st_size != row['bytes'] or sha256(part) != row['sha256']:
            raise ValueError('Downloaded archive checksum mismatch; partial preserved')
        # A hard link fails if any destination appeared concurrently.
        path.hardlink_to(part)
        part.unlink()
    elif path.stat().st_size != row['bytes'] or sha256(path) != row['sha256']:
        raise ValueError('Existing Raw archive differs from source lock')
    return path

class SourceArchive:
    def __init__(self, path, name):
        self.archive = zipfile.ZipFile(path)
        self.members = {}
        split, role = name.removesuffix('.zip').split('_')
        try:
            for item in self.archive.infolist():
                if item.is_dir():
                    continue
                pattern = rf'(?:{split}/)?{split}_{role}/(\d{{3}})/(\d{{8}})\.png'
                match = re.fullmatch(pattern, item.filename)
                if match is None:
                    raise ValueError('Unexpected ZIP member: ' + item.filename)
                seq, frame = match.groups()
                key = (seq, int(frame))
                if key in self.members:
                    raise ValueError('Duplicate source member identity')
                self.members[key] = item.filename
            expected = {(f'{s:03d}', f) for s in range(240 if split == 'train' else 30) for f in range(100)}
            if set(self.members) != expected:
                raise ValueError('Incomplete source archive census')
        except BaseException:
            self.archive.close()
            raise

    def frame(self, sequence, frame):
        from PIL import Image
        import numpy as np
        data = self.archive.read(self.members[(sequence, frame)])
        with Image.open(io.BytesIO(data)) as img:
            if img.mode != 'RGB' or img.size != (1280, 720):
                raise ValueError('Source frame mode or dimensions differ')
            return np.asarray(img).copy()

    def close(self):
        self.archive.close()
