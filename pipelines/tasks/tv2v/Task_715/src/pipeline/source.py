"""Fixed-VersionId, SHA-verified native source loading and fail-closed cache."""
import hashlib, json, pathlib, urllib.parse, uuid, os, tarfile
import boto3
import numpy as np
from PIL import Image
from .config import SOURCE_BINDING

def sha_file(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()

def fetch_verified(descriptor, destination):
    p = pathlib.Path(destination)
    size = descriptor.get('bytes', descriptor.get('size'))
    if p.exists():
        if not p.is_file() or p.stat().st_size != size or sha_file(p) != descriptor['sha256']:
            raise ValueError('source cache identity drift: ' + p.name)
        return p
    u = urllib.parse.urlsplit(descriptor['uri']); q = urllib.parse.parse_qs(u.query)
    if u.scheme != 's3' or not q.get('versionId') or q['versionId'][0] != descriptor['version_id']:
        raise ValueError('source artifact lacks an exact fixed VersionId')
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.parent / ('.source-' + uuid.uuid4().hex)
    response = boto3.client('s3', region_name='us-east-2').get_object(
        Bucket=u.netloc, Key=u.path.lstrip('/'), VersionId=descriptor['version_id'])
    if response.get('VersionId') != descriptor['version_id']:
        raise ValueError('source GET VersionId drift')
    try:
        with temp.open('xb') as f:
            for block in iter(lambda: response['Body'].read(8 * 1024 * 1024), b''):
                f.write(block)
        if temp.stat().st_size != size or sha_file(temp) != descriptor['sha256']:
            raise ValueError('source download SHA/length mismatch')
        os.link(temp, p)
    finally:
        response['Body'].close()
        if temp.exists(): temp.unlink()
    return p

class FrozenSource:
    def __init__(self, cache):
        self.cache = pathlib.Path(cache).resolve()
        binding_path = fetch_verified(SOURCE_BINDING, self.cache / 'reports/task-source-binding.json')
        self.binding = json.loads(binding_path.read_text())
        b = self.binding
        if (b['full_native_crc_decode_pairing'] != 'PASS' or b['native_sequences'] != 572
                or b['native_pairs'] != 59930 or b['candidate_count'] != 765):
            raise ValueError('frozen full source audit does not match task definition')
        art = b['artifacts']
        self.archive = fetch_verified(art['archive'], self.cache / 'vost-train-native.tar')
        inv = fetch_verified(art['native_member_inventory'], self.cache / 'reports/source-inventory.json')
        audit = fetch_verified(art['train_audit'], self.cache / 'reports/train-audit.json')
        self.inventory = json.loads(inv.read_text()); self.audit = json.loads(audit.read_text())
        self.members = {o['member']: o for o in self.inventory['objects']}
        if len(self.members) != self.inventory['object_count'] or len(self.members) != 119865:
            raise ValueError('duplicate/missing native inventory entries')
        if self.audit['status'] != 'TRAIN_NATIVE_DECODE_PAIRING_AND_CANDIDATE_AUDIT_PASS':
            raise ValueError('source audit is not complete')
        self.sequences = {s['sequence']: s for s in self.audit['sequences']}
        self.source_uri = art['archive']['uri']

    def ensure_sequences(self, candidates):
        wanted = set()
        for c in candidates:
            seq = self.sequences[c['sequence']]
            for row in seq['frames']:
                wanted.add(f"VOST/JPEGImages/{c['sequence']}/{row['stem']}.jpg")
                wanted.add(f"VOST/Annotations/{c['sequence']}/{row['stem']}.png")
        missing = {m for m in wanted if not (self.cache / 'raw' / m).exists()}
        if not wanted <= set(self.members): raise ValueError('unknown source member')
        if missing:
            with tarfile.open(self.archive) as tar:
                for entry in tar:
                    if entry.name not in missing: continue
                    if not entry.isfile() or pathlib.PurePosixPath(entry.name).is_absolute() or '..' in pathlib.PurePosixPath(entry.name).parts:
                        raise ValueError('unsafe native tar member')
                    data = tar.extractfile(entry).read(); desc = self.members[entry.name]
                    if len(data) != desc['size'] or hashlib.sha256(data).hexdigest() != desc['sha256']:
                        raise ValueError('native archive member identity drift')
                    p = self.cache / 'raw' / entry.name; p.parent.mkdir(parents=True, exist_ok=True)
                    with p.open('xb') as f: f.write(data)
                    missing.remove(entry.name)
            if missing: raise ValueError('native tar lacks selected source member')

    def frames(self, candidate):
        seq = candidate['sequence']; record = self.sequences[seq]
        for row in record['frames']:
            items = []
            for kind, suffix in [('JPEGImages', '.jpg'), ('Annotations', '.png')]:
                name = f"VOST/{kind}/{seq}/{row['stem']}{suffix}"; p = self.cache / 'raw' / name; d = self.members[name]
                if p.is_symlink() or p.stat().st_size != d['size'] or sha_file(p) != d['sha256']:
                    raise ValueError('native extracted source member drift')
                with Image.open(p) as image:
                    image.load(); items.append(np.array(image.convert('RGB') if kind == 'JPEGImages' else image))
            rgb, mask = items
            if mask.ndim != 2 or mask.dtype != np.uint8 or rgb.shape != (candidate['height'], candidate['width'], 3) or rgb.shape[:2] != mask.shape:
                raise ValueError('native decode/type/geometry mismatch')
            yield row['stem'], rgb, mask

    def annotation_sha(self, candidate):
        h = hashlib.sha256()
        for row in self.sequences[candidate['sequence']]['frames']:
            name = f"VOST/Annotations/{candidate['sequence']}/{row['stem']}.png"
            h.update(bytes.fromhex(self.members[name]['sha256']))
        return h.hexdigest()
