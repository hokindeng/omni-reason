"""Generate unchanged-view publisher RGB/depth pairs from admitted ZIP members."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from fractions import Fraction

import imageio_ffmpeg
from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from .config import FILES, PIPELINE_NAME, PROMPT, RAW_PREFIX, TASK_ID, TASK_NAME, VERSION
from .source_inventory import ARCHIVES, canonical, safe_member


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def command(args, deadline, timeout=180):
    remaining = min(timeout, deadline - time.time() - 3)
    if remaining <= 0:
        raise TimeoutError('Fixed workload deadline reached')
    result = subprocess.run(args, capture_output=True, text=True, timeout=remaining)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}): {result.stderr[-5000:]}')
    return result


def inspect_video(path, deadline, regular=False):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    result = command([ffmpeg, '-nostdin', '-hide_banner', '-v', 'info', '-threads', '1',
        '-i', str(path), '-map', '0:v:0', '-vf', 'showinfo', '-fps_mode', 'passthrough',
        '-an', '-f', 'null', '-'], deadline)
    if re.search(r'(?i)(error while decoding|corrupt decoded frame|invalid data found)', result.stderr):
        raise ValueError('Video decode reported damaged frames')
    rate = re.search(r'config in time_base:.*frame_rate:\s*(\d+)/(\d+)', result.stderr)
    if rate is None:
        raise ValueError('Missing decoded frame-rate evidence')
    fps = float(Fraction(int(rate[1]), int(rate[2])))
    frames = re.findall(r'\bn:\s*(\d+)\s+pts:.*?pts_time:([-\d.e+]+).*?\bs:(\d+)x(\d+)', result.stderr)
    formats = re.findall(r'\bn:\s*\d+\s+pts:.*?\bfmt:(\S+)', result.stderr)
    if len(formats) != len(frames) or set(formats) != {'yuv420p'}:
        raise ValueError('Require native publisher yuv420p; no silent pixel format conversion')
    if len(frames) < 30 or fps != 30:
        raise ValueError('Require a complete >=1-second source motion at native30fps')
    width, height = int(frames[0][2]), int(frames[0][3])
    for i, (n, timestamp, w, h) in enumerate(frames):
        if int(n) != i or (int(w), int(h)) != (width, height):
            raise ValueError('Non-contiguous decoded frames or dimension drift')
        if regular and abs(float(timestamp) - i / fps) > 0.00005:
            raise ValueError('Output frame PTS does not equal n/30')
    return {'width': width, 'height': height, 'fps': fps, 'num_frames': len(frames)}


def psnr(source, target, deadline):
    result = command([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-hide_banner', '-threads', '1',
        '-i', str(source), '-threads', '1', '-i', str(target), '-filter_complex_threads', '1',
        '-lavfi', '[0:v]settb=AVTB,setpts=N/(30*TB)[a];[1:v]settb=AVTB,setpts=N/(30*TB)[b];[a][b]psnr',
        '-an', '-f', 'null', '-'], deadline)
    found = re.search(r'PSNR .*average:([\d.]+|inf)', result.stderr)
    if found is None:
        raise ValueError('Missing PSNR evidence')
    value = float(found[1])
    if value < 45:
        raise ValueError(f'Publisher appearance fidelity below45dB: {value}')
    return 'inf' if math.isinf(value) else value


def transcode(source, target, properties, deadline):
    """Reset the timeline via a lossless raw YUV staging file.

    Direct AVI setpts transcode under the pinned FFmpeg can encode118 packets
    while its MP4 exposes117 decoded frames. Raw staging removes the inherited
    AVI frame-duration metadata; the exact raw byte count proves completeness.
    """
    width, height, count = (properties[k] for k in ('width', 'height', 'num_frames'))
    expected = width * height * 3 // 2 * count
    if width % 2 or height % 2 or expected > 1_000_000_000:
        raise ValueError('Unsupported yuv420p geometry or bounded raw frame bytes')
    if shutil.disk_usage(target.parent).free < expected + 12 * 1024**3:
        raise RuntimeError('Raw staging would violate12GiB free space')
    raw = target.with_suffix('.decoded.yuv')
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    start=time.monotonic()
    command([ffmpeg, '-nostdin', '-hide_banner', '-v', 'error', '-n', '-threads', '1',
        '-i', str(source), '-map', '0:v:0', '-fps_mode', 'passthrough', '-pix_fmt', 'yuv420p',
        '-an', '-f', 'rawvideo', str(raw)], deadline)
    if raw.stat().st_size != expected:
        raise ValueError('Raw decoded bytes do not match complete native source frames')
    decoded=time.monotonic()
    command([ffmpeg, '-nostdin', '-hide_banner', '-v', 'error', '-n',
        '-f', 'rawvideo', '-pixel_format', 'yuv420p', '-video_size', f'{width}x{height}',
        '-framerate', '30', '-i', str(raw), '-map', '0:v:0',
        '-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast', '-crf', '8',
        '-pix_fmt', 'yuv420p', '-an', '-map_metadata', '-1', '-movflags', '+faststart', str(target)], deadline)
    raw.unlink()
    return {'lossless_decode_seconds':decoded-start,'encode_seconds':time.monotonic()-decoded,
        'raw_staging_bytes':expected}


def load_inventory(path):
    data = json.loads(Path(path).read_text())
    claimed = data.pop('inventory_sha256')
    if hashlib.sha256(canonical(data)).hexdigest() != claimed:
        raise ValueError('Source inventory digest mismatch')
    data['inventory_sha256'] = claimed
    if data['schema'] != 'panda-source-admission-inventory/1' or data['record_id'] != '6337847':
        raise ValueError('Wrong inventory identity')
    records = {r['archive']: r for r in data['archives']}
    if set(records) != set(ARCHIVES):
        raise ValueError('All four archives must be admitted')
    for name, (size, md5, count) in ARCHIVES.items():
        if (records[name]['bytes'], records[name]['publisher_md5'], records[name]['pairs']) != (size, md5, count):
            raise ValueError('Publisher archive identity mismatch')
    if len(data['items']) != sum(v[2] for v in ARCHIVES.values()):
        raise ValueError('Incomplete inventory sample ledger')
    return data


def candidate_key(row):
    return row['archive'] + ':' + row['motion_id']


def sample_id(row):
    domain = row['archive'].removesuffix('.zip').removeprefix('PandaHandover_').lower()
    return f'{TASK_ID}_{domain}_{int(row["motion_id"]):06d}'


def candidates(data, selection=None):
    rows = {candidate_key(r): r for r in data['items']}
    if len(rows) != len(data['items']):
        raise ValueError('Duplicate candidate identity')
    if selection is not None:
        selected = json.loads(Path(selection).read_text())
        if selected['inventory_sha256'] != data['inventory_sha256'] or selected['scope'] != 'validation':
            raise ValueError('Validation selection is not bound to source inventory')
        keys = selected['candidate_keys']
        if len(set(keys)) != len(keys) or not keys or len(keys) > 8:
            raise ValueError('Validation requires1–8 distinct candidates')
        chosen = [rows[k] for k in keys]
        if len({r['trajectory_group_sha256'] for r in chosen}) != len(chosen):
            raise ValueError('Review examples must have distinct trajectory families')
        return chosen
    return sorted((r for r in rows.values() if r['disposition'] == 'train-candidate'),
        key=lambda r: (r['archive'], int(r['motion_id'])))


def validate_sample(folder, row, commit, deadline):
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != FILES:
        raise ValueError('Sample must contain exactly four files')
    if any(p.is_symlink() or not p.is_file() or p.stat().st_size == 0 for p in folder.iterdir()):
        raise ValueError('Sample contains unsafe/empty/non-file payload')
    if (folder / 'prompt.txt').read_text() != PROMPT + '\n':
        raise ValueError('Prompt drift')
    metadata = json.loads((folder / 'metadata.json').read_text())
    validate_metadata(metadata, sample_id=folder.name, expected_commit=commit, require_1_2=True)
    if metadata['task'] != {'id':TASK_ID,'name':TASK_NAME,'modality':'v2v'}:
        raise ValueError('Resume task identity mismatch')
    if metadata['pipeline'] != {'name':PIPELINE_NAME,'version':VERSION,'commit':commit}:
        raise ValueError('Resume pipeline identity mismatch')
    if metadata['optional'] != source_facts(row):
        raise ValueError('Resume stable source facts differ from the frozen task contract')
    if metadata['source'] != {'dataset': 'PandaHandover Zenodo6337847', 'split': row['original_split'],
        'sample_id': row['motion_id'], 'uri': RAW_PREFIX + row['archive']}:
        raise ValueError('Resume source identity mismatch')
    for role in ('rgb', 'depth'):
        if metadata['optional']['source_members'][role] != row['members'][role]:
            raise ValueError('Resume source member hash mismatch')
    if metadata['optional']['trajectory_group_sha256'] != row['trajectory_group_sha256'] or metadata['optional']['disposition'] != row['disposition']:
        raise ValueError('Resume split identity mismatch')
    actual = {}
    for role in ('input', 'target'):
        actual[role] = inspect_video(folder / f'{role}_video.mp4', deadline, regular=True)
        if metadata['media'][role] != {'file': f'{role}_video.mp4', **actual[role]}:
            raise ValueError('Metadata and decoded media disagree')
    if actual['input'] != actual['target']:
        raise ValueError('RGB/depth timeline or geometry mismatch')
    return {'sample_id': folder.name, 'candidate_key': candidate_key(row), 'media': actual,
        'sample_fingerprint': metadata['identity']['sample_fingerprint'],
        'files': {p.name: {'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(folder.iterdir())}}


def source_facts(row):
    return {'source_members':{role:row['members'][role] for role in ('rgb','depth')},
        'trajectory_group_sha256':row['trajectory_group_sha256'],'disposition':row['disposition'],
        'domain':row['domain'],'license':'CC-BY-4.0','attribution':'Matija Mavsar, Jozef Stefan Institute',
        'doi':'10.5281/zenodo.6337847',
        'depth_representation':('publisher grayscale depth appearance; nearer visible surfaces are darker and '
            'farther visible surfaces are lighter; continuous depth ordering, not a binary mask or metric distance'),
        'transform':'Lossless native yuv420p staging then H264 CRF8 veryfast at30fps; complete decoded frame order; no spatial or depth remapping'}


def generate_one(row, archive_dir, output, commit, deadline, inventory_sha, remaining_output_bytes):
    started=time.monotonic()
    final = output / sample_id(row)
    if final.exists():
        return {**validate_sample(final, row, commit, deadline), 'status': 'valid-existing'}
    archive_path = archive_dir / row['archive']
    if archive_path.is_symlink() or archive_path.stat().st_size != ARCHIVES[row['archive']][0]:
        raise ValueError('Local archive size/identity mismatch')
    if shutil.disk_usage(output).free < 12 * 1024**3:
        raise RuntimeError('Less than12GiB free')
    work = Path(tempfile.mkdtemp(prefix='.task580-', dir=output.parent))
    try:
        sources = work / 'source'
        sources.mkdir()
        generated = work / sample_id(row)
        generated.mkdir()
        timings={}
        checkpoint=time.monotonic()
        with zipfile.ZipFile(archive_path) as archive:
            for role in ('rgb', 'depth'):
                member = row['members'][role]
                info = archive.getinfo(member['member'])
                if safe_member(info, archive_path.stem) != (role, row['motion_id']):
                    raise ValueError('Archive member pairing mismatch')
                path = sources / (role + '.avi')
                with archive.open(info) as src, path.open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1024*1024)
                if path.stat().st_size != member['bytes'] or sha(path) != member['sha256']:
                    raise ValueError('Admitted source member hash mismatch')
        timings['source_extract_hash_seconds']=time.monotonic()-checkpoint
        checkpoint=time.monotonic()
        properties = {role: inspect_video(sources / (role + '.avi'), deadline) for role in ('rgb','depth')}
        timings['source_decode_inspection_seconds']=time.monotonic()-checkpoint
        if properties['rgb'] != properties['depth']:
            raise ValueError('Source RGB/depth decoded alignment mismatch')
        scores = {}
        for src_role, dst_role in (('rgb','input'),('depth','target')):
            src, dst = sources / (src_role + '.avi'), generated / (dst_role + '_video.mp4')
            timings[dst_role]=transcode(src, dst, properties[src_role], deadline)
            checkpoint=time.monotonic()
            if inspect_video(dst, deadline, regular=True) != properties[src_role]:
                raise ValueError('Transcode changed source geometry/frame count/rate')
            scores[dst_role] = psnr(src, dst, deadline)
            timings[dst_role]['decoded_output_validation_psnr_seconds']=time.monotonic()-checkpoint
        (generated / 'prompt.txt').write_text(PROMPT + '\n')
        metadata = {'schema_version': '1.2', 'sample_id': sample_id(row),
            'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'v2v'},
            'source': {'dataset':'PandaHandover Zenodo6337847','split':row['original_split'],
                'sample_id':row['motion_id'],'uri': RAW_PREFIX+row['archive']},
            'media': {role: {'file':role+'_video.mp4',**properties[src]}
                for role,src in (('input','rgb'),('target','depth'))},
            'pipeline': {'name':PIPELINE_NAME,'version':VERSION,'commit':commit},
            'optional':source_facts(row),
            'identity': {}}
        metadata['identity'] = {'sample_fingerprint':compute_sample_fingerprint(metadata)}
        validate_metadata(metadata, sample_id=sample_id(row), expected_commit=commit, require_1_2=True)
        (generated/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
        report=validate_sample(generated,row,commit,deadline)
        if sum(v['bytes'] for v in report['files'].values()) > remaining_output_bytes:
            raise RuntimeError('Publishing this sample would exceed the allocation byte cap')
        # Atomic create, using an exclusive lock for this sole-writer pipeline.
        if final.exists():
            raise FileExistsError('Concurrent writer created output')
        generated.rename(final)
        timings['total_seconds']=time.monotonic()-started
        return {**report,'status':'generated','psnr_db':scores,'source_inventory_sha256':inventory_sha,
            'timings':timings}
    finally:
        shutil.rmtree(work)


def generate(args, repository):
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError('--num-samples must be positive')
    if args.max_output_bytes <= 0:
        raise ValueError('--max-output-bytes must be positive and allocation-bound')
    commit=resolve_clean_commit(repository)
    data=load_inventory(args.inventory)
    rows=candidates(data,args.selection)
    if args.num_samples is not None:
        rows=rows[:args.num_samples]
    if args.selection is None and not args.full_authorized:
        raise ValueError('No Full generation before merged GateB and explicit --full-authorized')
    args.output.mkdir(parents=True,exist_ok=True)
    report_path=args.report
    ledger_path=report_path.with_suffix('.ledger.jsonl')
    if report_path.exists() or ledger_path.exists() or args.output in report_path.parents:
        raise ValueError('Report must be new and outside four-file sample output')
    lock=args.output.parent/('.'+args.output.name+'.lock')
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    reports=[]
    started=time.time()
    total_bytes=sum(p.stat().st_size for p in args.output.glob('*/*') if p.is_file())
    try:
        if total_bytes>args.max_output_bytes:
            raise RuntimeError('Existing output already exceeds the allocation cap')
        for row in rows:
            try:
                record=generate_one(row,args.archive_dir,args.output,commit,args.deadline_epoch,
                    data['inventory_sha256'],args.max_output_bytes-total_bytes)
            except Exception as exc:
                with ledger_path.open('a') as f:
                    f.write(json.dumps({'candidate_key':candidate_key(row),'status':'failed',
                        'error_type':type(exc).__name__,'error':str(exc)},sort_keys=True)+'\n')
                raise
            reports.append(record)
            with ledger_path.open('a') as f:
                f.write(json.dumps({'candidate_key':candidate_key(row),'sample_id':record['sample_id'],
                    'status':record['status']},sort_keys=True)+'\n')
            if record['status']=='generated':
                total_bytes+=sum(v['bytes'] for v in record['files'].values())
            if total_bytes > args.max_output_bytes:
                raise RuntimeError('Output exceeds the declared allocation byte cap')
        result={'schema':'task580-generation-audit/1','commit':commit,'source_inventory_sha256':data['inventory_sha256'],
            'candidate_order':[candidate_key(r) for r in rows], 'sample_count':len(reports), 'samples':reports,
            'elapsed_seconds':time.time()-started,'ffmpeg_sha256':sha(imageio_ffmpeg.get_ffmpeg_exe()),
            'ffmpeg_version':imageio_ffmpeg.get_ffmpeg_version(),'selection_sha256':sha(args.selection) if args.selection else None}
        report_path.write_text(json.dumps(result,indent=2)+'\n')
        return result
    finally:
        os.close(fd)
        lock.unlink()
