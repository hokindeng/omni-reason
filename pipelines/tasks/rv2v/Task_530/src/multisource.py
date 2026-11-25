"""Version-bound CTC adapters; offline generation, no cloud writes."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import cv2
import numpy as np

from core.io import digest, dump, verify_existing
from core.metadata import compute_sample_fingerprint, validate_sample_directory
from .config import TASK_ID, TASK_NAME, PIPELINE_NAME, PROMPT
from .source import parse_tracks, family_of

FREEZE = '1e09d51cf43deddb9fdec9437c101c6873767b1b67de5afb426db48132e827b0'
FPS, FRAMES, RADIUS = 6, 24, 14


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()


def load_catalog(task_root, catalog, count=None):
    root = task_root / 'config/expanded'
    if digest(root / 'manifest.json') != FREEZE:
        raise ValueError('Source freeze identity changed')
    manifest = json.loads((root / 'manifest.json').read_text())
    if digest(root / 'candidates.json') != manifest['candidates_sha256']:
        raise ValueError('Candidate identity changed')
    candidates = json.loads((root / 'candidates.json').read_text())
    if len(candidates) != manifest['candidate_count']:
        raise ValueError('Candidate count mismatch')
    identities = [(u['dataset'], u['sequence'], u['query_track'], u['start_frame'], u['end_frame']) for u in candidates]
    if len(set(identities)) != len(candidates) or identities != sorted(identities):
        raise ValueError('Candidate identities must be unique and sorted')
    for i, unit in enumerate(candidates, 1):
        if unit['ordinal'] != i or unit['sample_id'] != f'{TASK_ID}_{TASK_NAME}_{i:09d}':
            raise ValueError('Noncanonical candidate ordinal')
        if unit['end_frame'] - unit['start_frame'] + 1 != FRAMES:
            raise ValueError('Expected exactly 24 source frames')
    if catalog == 'expanded-validation':
        chosen = manifest['validation_preview_members']
        lookup = {u['sample_id']: u for u in candidates}
        if len({u['sample_id'] for u in chosen}) != len(chosen) or any(lookup.get(u['sample_id']) != u for u in chosen):
            raise ValueError('Validation not a unique subset of frozen census')
        if {u['dataset'] for u in chosen} != set(manifest['sources']):
            raise ValueError('Validation omits a source')
    elif catalog == 'expanded-census':
        chosen = candidates
    else:
        raise ValueError('Unknown expanded catalog')
    if count is not None:
        if not 1 <= count <= len(chosen):
            raise ValueError('num-samples outside frozen selection')
        chosen = chosen[:count]
    return manifest, chosen


class Adapter:
    def __init__(self, task_root, cache, candidate, manifest):
        self.candidate, self.cache = candidate, Path(cache)
        path = task_root / 'config/expanded' / (candidate['dataset'] + '-source-ledger.json')
        self.ledger_sha = digest(path)
        if self.ledger_sha != manifest['sources'][candidate['dataset']]['ledger_sha256']:
            raise ValueError('Source inventory drift')
        self.ledger = json.loads(path.read_text())
        self.objects = {r['key']: r for r in self.ledger['objects']}
        if len(self.objects) != len(self.ledger['objects']):
            raise ValueError('Duplicate source key')
        seq = re.escape(candidate['sequence'])
        self.rgb, self.tra = {}, {}
        lineage = []
        for key, record in self.objects.items():
            if record['kind'] == 'lineage' and re.search('/' + seq + r'_GT/TRA/man_track.txt$', key):
                lineage.append(key)
            match = re.search('/' + seq + r'/t(\d+)\.tiff?$', key)
            if match and record['kind'] == 'rgb':
                self.rgb[int(match[1])] = key
            match = re.search('/' + seq + r'_GT/TRA/man_track(\d+)\.tiff?$', key)
            if match and record['kind'] == 'tra':
                self.tra[int(match[1])] = key
        if len(lineage) != 1:
            raise ValueError('Missing or ambiguous sequence lineage')
        self.lineage_key = lineage[0]
        self.tracks, self.children = parse_tracks(self.read(self.lineage_key).decode('utf-8-sig'))

    def read(self, key):
        record = self.objects[key]
        if not record.get('version_id') or record['version_id'] == 'null':
            raise ValueError('Unversioned source')
        path = self.cache / (record['sha256'] + '.bin')
        if path.is_symlink() or digest(path) != record['sha256']:
            raise ValueError('Source cache drift: ' + key)
        return path.read_bytes()

    def required(self):
        c = self.candidate
        return [self.lineage_key] + [key for f in range(c['start_frame'], c['end_frame'] + 1) for key in (self.rgb[f], self.tra[f])]

    def frames(self):
        for f in range(self.candidate['start_frame'], self.candidate['end_frame'] + 1):
            raw, mask = [cv2.imdecode(np.frombuffer(self.read(key), np.uint8), cv2.IMREAD_UNCHANGED) for key in (self.rgb[f], self.tra[f])]
            if raw is None or mask is None or raw.ndim != 2 or raw.shape != mask.shape:
                raise ValueError('RGB/TRA decoding or alignment failure')
            if raw.dtype.kind not in 'ui' or mask.dtype.kind not in 'ui':
                raise ValueError('Unexpected source pixel type')
            yield f, raw, mask


def active_lineage(tracks, children, query, start, end):
    if query not in tracks or not tracks[query][0] <= start <= tracks[query][1] < end:
        raise ValueError('Query must exist initially and divide within the window')
    family = family_of(query, children)
    for ident in family:
        lo, hi, _ = tracks[ident]
        if lo <= end and hi < end:
            kids = children.get(ident, [])
            if len(kids) != 2 or any(tracks[k][0] != hi + 1 for k in kids):
                raise ValueError('Incomplete or nonadjacent visible branch')
    active = [sorted(i for i in family if tracks[i][0] <= f <= tracks[i][1]) for f in range(start, end + 1)]
    if active[0] != [query] or any(not row for row in active):
        raise ValueError('Future-labelled Reference or lineage gap')
    return active


def render_case(adapter):
    c = adapter.candidate
    active = active_lineage(adapter.tracks, adapter.children, c['query_track'], c['start_frame'], c['end_frame'])
    frames = list(adapter.frames())
    lo, hi = map(float, np.percentile(np.concatenate([raw[::8, ::8].ravel() for _, raw, _ in frames]), [.5, 99.5]))
    if hi <= lo:
        raise ValueError('No display contrast')
    height, width = frames[0][1].shape
    scale = min(1, 1100 / max(height, width))
    size = (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2)
    if min(size) < 2:
        raise ValueError('Invalid display size')
    sx, sy = size[0] / width, size[1] / height
    inputs, targets, records = [], [], []
    for (f, raw, mask), ids in zip(frames, active):
        if raw.shape != (height, width):
            raise ValueError('Geometry changes within clip')
        gray = np.clip((raw.astype(np.float64) - lo) * 255 / (hi - lo), 0, 255).astype(np.uint8)
        image = cv2.cvtColor(cv2.resize(gray, size, interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_GRAY2BGR)
        target, marks = image.copy(), []
        for ident in ids:
            yy, xx = np.where(mask == ident)
            if len(xx) < 9:
                raise ValueError('Missing or undersized relevant marker')
            center = (int(round(float(xx.mean()) * sx)), int(round(float(yy.mean()) * sy)))
            cv2.circle(target, center, RADIUS, (255, 255, 0), 2, lineType=cv2.LINE_8)
            marks.append({'track': ident, 'center': list(center), 'radius': RADIUS})
        inputs.append(image); targets.append(target)
        records.append({'source_frame': f, 'active_ids': ids, 'marks': marks})
    return inputs, targets, records, [lo, hi], size


def encode(path, frames):
    height, width = frames[0].shape[:2]
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-r', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    subprocess.run(cmd, input=b''.join(f.tobytes() for f in frames), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def generate(task_root, cache, output, commit, count, catalog):
    cv2.setNumThreads(1)
    manifest, candidates = load_catalog(task_root, catalog, count)
    selection_sha = hashlib.sha256(canonical(candidates)).hexdigest()
    # Selection identity must not depend on --num-samples: first-N/resume stable.
    _, complete_selection = load_catalog(task_root, catalog)
    selection_sha = hashlib.sha256(canonical(complete_selection)).hexdigest()
    result = {'status': 'LOCAL_CANONICAL_PREPARATION', 'pipeline_commit': commit, 'catalog': catalog, 'processed': 0, 'skipped': 0, 'samples': [], 'formal_gate': False}
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError('Output cannot be symlink')
    for candidate in candidates:
        dest = output / candidate['sample_id']
        ledger_sha = manifest['sources'][candidate['dataset']]['ledger_sha256']
        if dest.exists() or dest.is_symlink():
            meta = verify_existing(dest, commit, candidate, selection_sha, ledger_sha, PROMPT)
            if meta['optional'].get('source_manifest_sha256') != FREEZE:
                raise ValueError('Source manifest drift')
            result['skipped'] += 1
        else:
            adapter = Adapter(task_root, cache, candidate, manifest)
            inputs, targets, frames, contrast, size = render_case(adapter)
            with tempfile.TemporaryDirectory(prefix='task530-expanded-', dir=output.parent) as temp:
                sample = Path(temp) / candidate['sample_id']; (sample / 'reference').mkdir(parents=True)
                encode(sample / 'input_video.mp4', inputs); encode(sample / 'target_video.mp4', targets)
                reference = sample / 'reference/query.png'
                if not cv2.imwrite(str(reference), targets[0]):
                    raise ValueError('Reference write failed')
                (sample / 'prompt.txt').write_text(PROMPT + '\n')
                payload = {name: digest(sample / name) for name in ['input_video.mp4', 'target_video.mp4', 'prompt.txt', 'reference/query.png']}
                meta = {
                    'schema_version': '1.0', 'sample_id': candidate['sample_id'],
                    'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'rv2v'},
                    'source': {'dataset': 'CTC_' + candidate['dataset'], 'split': 'training', 'sample_id': f"{candidate['sequence']}:query-{candidate['query_track']}:frames-{candidate['start_frame']}-{candidate['end_frame']}", 'uri': 's3://__OMNI_TV2V_BUCKET__/raw/M-78_ctc_2d/' + candidate['dataset'] + '/train/'},
                    'media': {role: {'file': role + '_video.mp4', 'width': size[0], 'height': size[1], 'fps': FPS, 'num_frames': FRAMES} for role in ['input', 'target']},
                    'reference': {'directory': 'reference', 'assets': [{'path': 'reference/query.png', 'mime_type': 'image/png', 'bytes': reference.stat().st_size, 'sha256': digest(reference), 'properties': {'width': size[0], 'height': size[1]}}]},
                    'pipeline': {'name': PIPELINE_NAME, 'version': '0.2.0', 'commit': commit},
                    'optional': {'candidate': candidate, 'selection_sha256': selection_sha, 'source_ledger_sha256': ledger_sha, 'source_manifest_sha256': FREEZE, 'source_objects': [adapter.objects[k] for k in adapter.required()], 'source_origin_type': adapter.ledger['origin_type'], 'source_split_group': candidate['split_group'], 'source_id': candidate['dataset'].lower().replace('+', '-plus'), 'strata': ['source:' + candidate['dataset'].lower().replace('+', '-plus')], 'frames': frames, 'contrast_low_high': contrast, 'payload_sha256': payload, 'prompt': PROMPT, 'reference_input_frame_index': 0, 'reference_contains_future_labels': False, 'timing': '24 contiguous source frames displayed at 6 fps; not biological acquisition time.', 'human_review': 'No Owner or Human Evaluator decision inferred.', 'stage': 'local-canonical-preparation'},
                    'identity': {'sample_fingerprint': ''}}
                meta['identity']['sample_fingerprint'] = compute_sample_fingerprint(meta)
                dump(sample / 'metadata.json', meta); validate_sample_directory(sample, expected_commit=commit)
                if dest.exists() or dest.is_symlink():
                    raise FileExistsError('Concurrent destination; refuse overwrite')
                os.rename(sample, dest)
            result['processed'] += 1
        result['samples'].append({'sample_id': candidate['sample_id'], 'fingerprint': meta['identity']['sample_fingerprint']})
        print('SAMPLE ' + candidate['sample_id'], flush=True)
    return result
