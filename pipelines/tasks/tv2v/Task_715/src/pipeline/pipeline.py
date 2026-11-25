"""Complete-native-timeline rendering, independent media audit and atomic resume."""
import pathlib, json, hashlib, subprocess, os, fcntl, uuid
from fractions import Fraction
import numpy as np
from scipy.ndimage import distance_transform_edt
from core.base import resolve_clean_commit, validate_metadata, compute_sample_fingerprint
from .config import TASK_ID, TASK_NAME, VERSION, FPS, PROMPT, select_candidates, effective_config
from .source import FrozenSource, sha_file, canonical
FILES = ('input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json')

def sample_id(c):
    return f'{TASK_ID}_{TASK_NAME}_{c["ordinal"]:06d}'

def render_frame(rgb, mask, instance_id, marker_xy, first):
    if instance_id in (0, 255): raise ValueError('background/void cannot be selected')
    foreground = mask == instance_id
    target = rgb.copy()
    target[foreground] = ((rgb[foreground].astype(np.uint16) + np.array([255, 0, 0], np.uint16) + 1) // 2).astype(np.uint8)
    input_frame = rgb.copy()
    if first:
        x, y = marker_xy
        yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
        outer = (xx-x)**2 + (yy-y)**2 <= 64
        inner = (xx-x)**2 + (yy-y)**2 <= 36
        if x < 8 or y < 8 or x+8 >= mask.shape[1] or y+8 >= mask.shape[0] or not foreground[outer].all():
            raise ValueError('first-frame marker cannot fit selected native ID')
        d = distance_transform_edt(np.pad(foreground, 1, constant_values=False))[1:-1, 1:-1]
        oy, ox = np.unravel_index(np.argmax(d), d.shape)
        if (int(ox), int(oy)) != (x, y) or d[y, x] < 10:
            raise ValueError('marker differs from padded deterministic distance maximum')
        input_frame[outer] = [0, 0, 0]; input_frame[inner] = [255, 255, 0]
    return input_frame, target

def encode(path, width, height):
    args = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s:v', f'{width}x{height}', '-r', str(FPS), '-i', 'pipe:0',
            '-an', '-vf', 'scale=in_range=full:out_range=limited:out_color_matrix=bt709',
            '-filter_threads', '1', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
            '-threads', '1', '-pix_fmt', 'yuv420p', '-color_range', 'tv',
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
            '-map_metadata', '-1', '-movflags', '+faststart', str(path)]
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

def probe(path, candidate):
    v = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', str(path)],
                                 check=True, capture_output=True, text=True).stdout)
    if len(v['streams']) != 1: raise ValueError('canonical media must contain one video stream and no audio')
    s = v['streams'][0]
    expected = (candidate['width'], candidate['height'], candidate['num_frames'])
    actual = (s['width'], s['height'], int(s['nb_read_frames']))
    if (actual != expected or Fraction(s['avg_frame_rate']) != FPS or s['codec_name'] != 'h264'
            or s['pix_fmt'] != 'yuv420p' or abs(float(s['duration']) - expected[2]/FPS) > 1e-4
            or any(s.get(k) != 'bt709' for k in ['color_space', 'color_primaries', 'color_transfer'])
            or s.get('color_range') != 'tv'):
        raise ValueError('media frame/count/time/geometry/codec/color mismatch')
    return {'file': pathlib.Path(path).name, 'width': actual[0], 'height': actual[1], 'fps': FPS, 'num_frames': actual[2]}

def decode_frames(path, candidate):
    nbytes = candidate['width'] * candidate['height'] * 3
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path), '-an',
                          '-filter_threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(candidate['num_frames']):
            buf = bytearray()
            while len(buf) < nbytes:
                block = p.stdout.read(nbytes-len(buf))
                if not block: raise ValueError('truncated video decode')
                buf.extend(block)
            yield np.frombuffer(buf, dtype=np.uint8).reshape(candidate['height'], candidate['width'], 3)
        if p.stdout.read(1): raise ValueError('unexpected extra decoded frame')
        if p.wait() != 0: raise ValueError('video decode failure')
    finally:
        if p.poll() is None: p.kill(); p.wait()
        p.stdout.close(); p.stderr.close()

def media_audit(directory, candidate, source):
    media = {r: probe(directory / (r+'_video.mp4'), candidate) for r in ('input', 'target')}
    decoders = {r: iter(decode_frames(directory / (r+'_video.mp4'), candidate)) for r in ('input', 'target')}
    sums = {'input': 0, 'target': 0}; pixels = 0; maxima = {'input': 0, 'target': 0}
    unique = {'input': set(), 'target': set()}; source_h = hashlib.sha256(); void_counts = []
    marker = (candidate['marker']['x'], candidate['marker']['y'])
    for index, (_, rgb, mask) in enumerate(source.frames(candidate)):
        expected_input, expected_target = render_frame(rgb, mask, candidate['instance_id'], marker, index == 0)
        source_h.update(hashlib.sha256(rgb.tobytes()).digest()); valid = mask != 255; pixels += int(valid.sum())*3
        void_counts.append(int((~valid).sum()))
        for role, expected in [('input', expected_input), ('target', expected_target)]:
            decoded = next(decoders[role]); unique[role].add(hashlib.sha256(decoded.tobytes()).hexdigest())
            diff = np.abs(decoded.astype(np.int16) - expected.astype(np.int16))
            sums[role] += int(diff[valid].sum()); maxima[role] = max(maxima[role], int(diff[valid].max()) if valid.any() else 0)
    for d in decoders.values():
        try: next(d)
        except StopIteration: pass
        else: raise ValueError('unexpected decoder frame')
    if source_h.hexdigest() != candidate['source_decoded_timeline_sha256'] or any(len(v) <= 1 for v in unique.values()):
        raise ValueError('source timeline drift or frozen decoded output')
    return media, {'full_decode': 'PASS', 'source_timeline_sha256': source_h.hexdigest(),
                   'preencode_semantics': 'native ID exact overlay; unchanged other IDs and void; first input marker only',
                   'valid_channel_values': pixels, 'decoded_rgb_mae_on_known_support': {r: sums[r]/pixels for r in sums},
                   'decoded_rgb_max_error_on_known_support': maxima,
                   'decoded_unique_frames': {r: len(v) for r, v in unique.items()}, 'void_counts': void_counts,
                   'compression_is_lossy': True}

def make_metadata(candidate, source, commit, media):
    seq = source.sequences[candidate['sequence']]
    metadata = {'schema_version': '1.2', 'sample_id': sample_id(candidate),
                'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'v2v'},
                'source': {'dataset': 'VOST', 'split': 'train', 'sample_id': candidate['sequence']+'/instance_'+str(candidate['instance_id']), 'uri': source.source_uri},
                'media': media, 'pipeline': {'name': TASK_NAME, 'version': VERSION, 'commit': commit},
                'optional': {'native_sequence': candidate['sequence'], 'native_instance_id': candidate['instance_id'],
                             'frame_stems': [r['stem'] for r in seq['frames']],
                             'marker_xy': [candidate['marker']['x'], candidate['marker']['y']],
                             'annotation_timeline_sha256': source.annotation_sha(candidate),
                             'void_pixels_per_frame': [r['void_pixels'] for r in seq['frames']]},
                'identity': {'sample_fingerprint': ''}}
    metadata['identity']['sample_fingerprint'] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id(candidate), expected_commit=commit, require_1_2=True)
    return metadata

def file_inventory(directory):
    if set(p.name for p in directory.iterdir()) != set(FILES): raise ValueError('sample must contain exactly four canonical files')
    result = {}
    for name in FILES:
        p = directory / name
        if not p.is_file() or p.is_symlink() or not p.stat().st_size: raise ValueError('missing/empty/nonregular canonical file')
        result[name] = {'bytes': p.stat().st_size, 'sha256': sha_file(p)}
    return result

def verify_completed(directory, receipt, candidate, source, commit):
    if not receipt.exists(): raise ValueError('existing output lacks completed receipt; refuse overwrite')
    r = json.loads(receipt.read_text())
    if r['files'] != file_inventory(directory): raise ValueError('existing output differs from immutable receipt; refuse overwrite')
    metadata = json.loads((directory / 'metadata.json').read_text())
    validate_metadata(metadata, sample_id=sample_id(candidate), expected_commit=commit, require_1_2=True)
    media = {role: probe(directory / (role+'_video.mp4'), candidate) for role in ('input', 'target')}
    if metadata != make_metadata(candidate, source, commit, media) or (directory/'prompt.txt').read_text() != PROMPT+'\n':
        raise ValueError('existing candidate/prompt/source identity differs; refuse overwrite')
    if r['commit'] != commit or r['candidate'] != candidate or r['media'] != media:
        raise ValueError('existing receipt is stale; refuse overwrite')
    return r

def generate_one(output, candidate, source, commit):
    sid = sample_id(candidate); dest = output / sid; receipt = output / '_control' / (sid+'.json')
    if dest.exists(): return verify_completed(dest, receipt, candidate, source, commit), True
    if receipt.exists(): raise ValueError('orphan receipt; refuse generation/overwrite')
    temporary = output / ('.pending-'+sid)
    temporary.mkdir()  # Any interrupted partial output fails closed for inspection.
    encoders = {role: encode(temporary/(role+'_video.mp4'), candidate['width'], candidate['height']) for role in ('input', 'target')}
    marker = (candidate['marker']['x'], candidate['marker']['y'])
    try:
        count = 0
        for index, (_, rgb, mask) in enumerate(source.frames(candidate)):
            a, b = render_frame(rgb, mask, candidate['instance_id'], marker, index == 0)
            encoders['input'].stdin.write(a.tobytes()); encoders['target'].stdin.write(b.tobytes()); count += 1
        if count != candidate['num_frames']: raise ValueError('native source frame count drift')
        for encoder in encoders.values():
            encoder.stdin.close()
            if encoder.wait() != 0: raise ValueError('video encoding failed')
        media, audit = media_audit(temporary, candidate, source)
        metadata = make_metadata(candidate, source, commit, media)
        (temporary/'prompt.txt').write_text(PROMPT+'\n', encoding='utf-8')
        (temporary/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        record = {'sample_id': sid, 'candidate': candidate, 'commit': commit, 'media': media,
                  'files': file_inventory(temporary), 'audit': audit}
        # Directory and receipt are create-only; an interrupted transaction cannot be silently resumed.
        dest.mkdir()  # Exclusive reservation; never replace even an empty existing directory.
        for name in FILES:
            os.link(temporary/name, dest/name)
        for name in FILES:
            (temporary/name).unlink()
        temporary.rmdir()
        with receipt.open('x', encoding='utf-8') as f: json.dump(record, f, ensure_ascii=False, indent=2); f.write('\n')
        return record, False
    finally:
        for encoder in encoders.values():
            if encoder.poll() is None: encoder.kill(); encoder.wait()
            if encoder.stderr: encoder.stderr.close()

def repository_root():
    return pathlib.Path(subprocess.run(['git', '-C', str(pathlib.Path(__file__).parent), 'rev-parse', '--show-toplevel'],
                                      check=True, capture_output=True, text=True).stdout.strip()).resolve()

def environment_check(task_root):
    import importlib.metadata
    for line in (task_root/'requirements.txt').read_text().splitlines():
        if not line or line.startswith('#'): continue
        name, version = line.split('==')
        if importlib.metadata.version(name) != version: raise ValueError('locked dependency differs: '+name)
    import sys
    if sys.version_info[:3] != (3, 12, 3): raise ValueError('formal generation requires Python 3.12.3')
    for line in (task_root/'environment-lock.txt').read_text().splitlines():
        if '=' not in line or '==' in line or line.startswith('#'): continue
        name, version = line.split('=', 1)
        actual = subprocess.run(['dpkg-query', '-W', '-f=${Version}', name], check=True, capture_output=True, text=True).stdout
        if actual != version: raise ValueError('locked OS package differs: '+name)

def run(args):
    from .config import ROOT
    repository = repository_root(); commit = resolve_clean_commit(repository); environment_check(ROOT)
    cache = pathlib.Path(args.cache_dir).resolve() if args.cache_dir else repository.parent/'task715-cache'
    output = pathlib.Path(args.output_dir).resolve() if args.output_dir else repository.parent/'task715-output'
    if cache.is_relative_to(repository) or output.is_relative_to(repository): raise ValueError('cache/output must be outside clean repository')
    output.mkdir(parents=True, exist_ok=True); control = output/'_control'; control.mkdir(exist_ok=True)
    with (control/'generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = FrozenSource(cache); candidates = select_candidates(source.audit, args.selection, args.num_samples)
        source.ensure_sequences(candidates); records = []; generated = skipped = 0
        for candidate in candidates:
            r, skip = generate_one(output, candidate, source, commit); records.append(r)
            skipped += int(skip); generated += int(not skip)
            print(json.dumps({'sample_id': r['sample_id'], 'action': 'verified-skip' if skip else 'generated'}), flush=True)
        report = {'status': 'COMPLETE_NATIVE_FOUR_FILE_MEDIA_METADATA_PASS', 'commit': commit,
                  'config': effective_config(args.selection), 'candidate_count': source.audit['candidate_count'],
                  'selected_sample_ids': [r['sample_id'] for r in records], 'generated': generated, 'skipped': skipped,
                  'samples': records}
        # Invocation audit is outside canonical samples and may record distinct resume attempts.
        p = control/('invocation-'+uuid.uuid4().hex+'.json'); p.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({'status': report['status'], 'generated': generated, 'skipped': skipped}), flush=True)
        return report
