"""Deterministic, local-output generation from immutable Raw objects."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import gzip
import json
import os
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from core.base import compute_sample_fingerprint, validate_metadata

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / 'config.json').read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def clean_commit():
    repo = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', repo, 'status', '--porcelain', '--untracked-files=all'], text=True)
    if dirty:
        raise ValueError('Generation requires a clean committed worktree')
    return subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip()


def probe(path):
    d = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', str(path)]))
    v = next(v for v in d['streams'] if v['codec_type'] == 'video')
    return dict(width=v['width'], height=v['height'], fps=float(Fraction(v['avg_frame_rate'])), num_frames=int(v['nb_read_frames']))


def decode(path, start, count):
    p = probe(path)
    if start < 0 or count <= 0 or start + count > p['num_frames']:
        raise ValueError('Window exceeds source frames')
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '2', '-i', str(path), '-vf', f'trim=start_frame={start}:end_frame={start+count},setpts=PTS-STARTPTS', '-vsync', '0', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-threads', '2', 'pipe:1'])
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, p['height'], p['width'], 3).copy()
    if len(a) != count:
        raise ValueError('Decode frame count differs')
    return a, p


def encode(frames, path, fps):
    n, h, w, c = frames.shape
    if c != 3 or not n or w % 2 or h % 2:
        raise ValueError('Invalid native geometry for yuv420p')
    subprocess.run(['ffmpeg', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(Fraction(str(fps)).limit_denominator(1001000)), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-threads', '2', '-map_metadata', '-1', '-movflags', '+faststart', str(path)], input=frames.tobytes(), check=True)


def prepared_dex(candidate, prepared, inventory):
    arrays = []
    for cam in (candidate['input_camera'], candidate['target_camera']):
        frames = []
        for frame in range(candidate['start_frame'], candidate['start_frame'] + candidate['frame_count']):
            name = f"{candidate['source_id']}/{cam}/color_{frame:06d}.jpg"
            p = prepared / 'rgb' / name
            if name not in inventory or sha(p) != inventory[name]:
                raise ValueError('Prepared RGB member hash differs from frozen source census')
            with Image.open(p) as im:
                im.load()
                if im.size != (640, 480) or im.mode != 'RGB':
                    raise ValueError('Native DexYCB RGB geometry mismatch')
                frames.append(np.array(im))
        arrays.append(np.stack(frames))
    return *arrays, 30.0


def prepared_ucf(candidate, prepared):
    p = prepared / 'extracted' / candidate['source_id']
    if sha(p) != candidate['source_member_sha256']:
        raise ValueError('Prepared UCF source member hash differs from frozen census')
    target, properties = decode(p, candidate['start_frame'], candidate['frame_count'])
    if (properties['width'], properties['height']) != (candidate['width'], candidate['height']):
        raise ValueError('Prepared UCF native geometry differs')
    if abs(properties['fps'] - float(Fraction(candidate['fps_rational']))) > 1e-8:
        raise ValueError('Prepared UCF timebase differs')
    inp = np.stack([np.array(Image.fromarray(f).convert('L').convert('RGB')) for f in target])
    return inp, target, properties['fps']


def load_candidates(selection):
    manifest = ROOT / CONFIG['candidate_manifest']['path']
    if sha(manifest) != CONFIG['candidate_manifest']['sha256']:
        raise ValueError('Frozen candidate manifest changed')
    all_rows = [json.loads(line) for line in gzip.decompress(manifest.read_bytes()).splitlines()]
    if len(all_rows) != CONFIG['candidate_manifest']['count']:
        raise ValueError('Candidate count drift')
    if [r['ordinal'] for r in all_rows] != list(range(1, len(all_rows) + 1)):
        raise ValueError('Candidate IDs are not unique canonical ordinals')
    ids = CONFIG['validation_ordinals'] if selection == 'validation' else [r['ordinal'] for r in all_rows]
    if ids != sorted(set(ids)) or not set(ids) <= set(range(1, len(all_rows) + 1)):
        raise ValueError('Invalid representative selection')
    return [all_rows[i-1] for i in ids]


def prepare_inventory(prepared, candidates):
    if CONFIG['task_id'] == 592:
        return {}
    summary_path = prepared / 'census-summary.json'
    if sha(summary_path) != CONFIG['prepared_source']['summary_sha256']:
        raise ValueError('Full source census receipt differs')
    summary = json.loads(summary_path.read_text())
    source = CONFIG['sources'][0]
    if summary['archive_sha256'] != source['sha256'] or summary['archive_version_id'] != source['version_id'] or summary['gzip_crc'] != 'PASS':
        raise ValueError('Exact archive identity was not verified')
    inventory_path = prepared / 'rgb-inventory.jsonl'
    if sha(inventory_path) != CONFIG['prepared_source']['members_sha256']:
        raise ValueError('Frozen source member inventory changed')
    wanted = {f"{c['source_id']}/{cam}/color_{i:06d}.jpg" for c in candidates for cam in (c['input_camera'], c['target_camera']) for i in range(c['start_frame'], c['start_frame'] + c['frame_count'])}
    observed = {}
    with inventory_path.open() as stream:
        for line in stream:
            item = json.loads(line)
            if item['path'] in wanted:
                if item['path'] in observed:
                    raise ValueError('Duplicate retained member')
                observed[item['path']] = item['sha256']
    if set(observed) != wanted:
        raise ValueError('Incomplete synchronized prepared source')
    return observed


def prompt_for(candidate):
    return CONFIG['prompt']+'\n'


def verify_sample(path, candidate, commit, record=None):
    required = {'input_video.mp4','target_video.mp4','prompt.txt','metadata.json'}
    if CONFIG['modality'] == 'rv2v':
        required.add('reference')
    if {p.name for p in path.iterdir()} != required or any(p.is_symlink() for p in path.rglob('*')):
        raise ValueError('Sample payload shape mismatch')
    metadata = json.loads((path/'metadata.json').read_text())
    validate_metadata(metadata, sample_id=path.name, expected_commit=commit)
    if metadata['optional'] != candidate or (path/'prompt.txt').read_text() != prompt_for(candidate):
        raise ValueError('Candidate or exact prompt drift')
    for role in ('input','target'):
        observed = probe(path/f'{role}_video.mp4')
        declared = {k:v for k,v in metadata['media'][role].items() if k != 'file'}
        if observed != declared:
            raise ValueError('Actual media differs from metadata')
    if CONFIG['modality'] == 'rv2v':
        from core.base import validate_sample_directory
        validate_sample_directory(path, expected_commit=commit)
    observed = {p.relative_to(path).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(path.rglob('*')) if p.is_file()}
    if record is not None and observed != record:
        raise ValueError('Existing output byte identity drift; no overwrite')
    return observed


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--cache', type=Path, default=Path(os.environ.get('TASK_RAW_CACHE','/opt/task-raw-cache')))
    parser.add_argument('--output', type=Path, default=Path(os.environ.get('TASK_OUTPUT',f'/opt/task{CONFIG["task_id"]}-engineering')))
    parser.add_argument('--num-samples', type=int)
    parser.add_argument('--selection', choices=['validation','full'], default='validation')
    parser.add_argument('--prepared-source', type=Path, required=True)
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error('--num-samples must be positive')
    commit = clean_commit()
    candidates = load_candidates(args.selection)
    if args.num_samples is not None and args.num_samples > len(candidates):
        parser.error('Requested count exceeds selected frozen census')
    candidates = candidates[:args.num_samples]
    args.cache.mkdir(parents=True, exist_ok=True);args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args, commit, candidates)


def run(args, commit, candidates):
    identity = {'commit':commit,'config_sha256':sha(ROOT/'config.json'),'scope':args.selection,'candidate_manifest_sha256':CONFIG['candidate_manifest']['sha256']}
    identity_path = args.output/'run-identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Output run identity differs; use a new local output directory')
    if not identity_path.exists():
        identity_path.write_text(json.dumps(identity, indent=2)+'\n')
    source_members = prepare_inventory(args.prepared_source, candidates)
    created = skipped = 0
    for candidate in candidates:
        index = candidate['ordinal']
        sid = f'Task_{CONFIG["task_id"]}_{CONFIG["slug"]}_{index:09d}'
        path = args.output/sid; receipt = args.output/(sid+'.integrity.json')
        if path.exists():
            if not receipt.exists():
                raise ValueError('Unverified existing sample; retain and inspect')
            verify_sample(path,candidate,commit,json.loads(receipt.read_text()))
            skipped += 1;continue
        if receipt.exists():
            raise ValueError('Orphaned receipt; retain and inspect')
        if CONFIG['task_id'] == 590:
            inp,target,fps = prepared_dex(candidate,args.prepared_source,source_members)
        else:
            inp,target,fps = prepared_ucf(candidate,args.prepared_source)
        if inp.shape != target.shape or len(inp) != candidate['frame_count']:
            raise ValueError('Task pairing shape mismatch')
        tmp = Path(tempfile.mkdtemp(prefix='.'+sid+'-',dir=args.output))
        encode(inp,tmp/'input_video.mp4',fps);encode(target,tmp/'target_video.mp4',fps)
        (tmp/'prompt.txt').write_text(prompt_for(candidate))
        source = CONFIG['sources'][-1]
        meta = dict(schema_version='1.0' if CONFIG['modality']=='rv2v' else '1.2',sample_id=sid,
            task=dict(id=f'Task_{CONFIG["task_id"]}',name=CONFIG['slug'],modality='rv2v' if CONFIG['modality']=='rv2v' else 'v2v'),
            source=dict(dataset=CONFIG['dataset'],split=candidate['split'],sample_id=candidate['source_id'],uri=f's3://{source["bucket"]}/{source["key"]}'),
            media={role:dict(file=f'{role}_video.mp4',**probe(tmp/f'{role}_video.mp4')) for role in ('input','target')})
        if CONFIG['modality']=='rv2v':
            ref=tmp/'reference'/'first_frame.png';ref.parent.mkdir();Image.fromarray(target[0]).save(ref)
            meta['reference']=dict(directory='reference',assets=[dict(path='reference/first_frame.png',mime_type='image/png',bytes=ref.stat().st_size,sha256=sha(ref),properties=dict(width=target.shape[2],height=target.shape[1]))])
        meta['pipeline']=dict(name=CONFIG['slug'],version='0.2.0',commit=commit)
        meta['optional']=candidate;meta['identity']=dict(sample_fingerprint=compute_sample_fingerprint(meta))
        validate_metadata(meta, sample_id=sid, expected_commit=commit)
        (tmp/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
        # Rename only into a nonexistent sample path while holding the run lock.
        if path.exists():
            raise ValueError('Output appeared during generation')
        tmp.rename(path)
        inventory=verify_sample(path,candidate,commit)
        with receipt.open('x') as f:
            f.write(json.dumps(inventory,sort_keys=True,indent=2)+'\n')
        created+=1
        print(json.dumps({'sample_id':sid,'status':'PASS','frames':len(inp),'fps':fps}),flush=True)
    print(json.dumps({'scope':args.selection,'created':created,'skipped':skipped,'selected':len(candidates),'commit':commit}),flush=True)
    return 0
