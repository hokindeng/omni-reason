"""Bounded local Gate B preparation; no upload, Full mode or claimed human PASS."""
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from core.io import digest, dump, verify_existing
from core.metadata import compute_sample_fingerprint, validate_sample_directory
from .config import TASK_ID, TASK_NAME, PIPELINE_NAME, VERSION, PROMPT, FPS
from .source import Sequence, inspect, gray_image, marked
from .render import encode_video


def load_candidates(path):
    doc = json.loads(path.read_text())
    if doc['schema'] != 'task530-candidates/1' or doc['task_id'] != TASK_ID or doc['task_name'] != TASK_NAME:
        raise ValueError('Wrong candidate contract')
    cases = doc['cases']
    if [c['ordinal'] for c in cases] != list(range(1, len(cases)+1)):
        raise ValueError('Candidate order must be fixed, unique, contiguous ordinals')
    identities = [(c['sequence'], c['mother'], c['start'], c['end']) for c in cases]
    if len(set(identities)) != len(cases):
        raise ValueError('Duplicate query-window')
    for c in cases:
        if c['sequence'] not in ('01', '02') or not 0 <= c['start'] < c['end'] <= 91:
            raise ValueError('Invalid source window')
        if not c['strata'] or len(set(c['strata'])) != len(c['strata']):
            raise ValueError('Empty/duplicate Coverage strata')
    return cases


def choose(cases, num_samples=None):
    if num_samples is None:
        return cases
    if not 1 <= num_samples <= len(cases):
        raise ValueError('num-samples must be inside frozen candidate count')
    return cases[:num_samples]


def catalog_paths(task_root, catalog):
    if catalog == 'validation':
        return task_root / 'config/validation-candidates.json', task_root / 'config/source-ledger.json'
    if catalog == 'hela-census':
        selection = task_root / 'config/hela-census-candidates.json'
        ledger = task_root / 'config/hela-source-ledger.json'
        report = json.loads((task_root / 'config/hela-quality-census.json').read_text())
        if (digest(selection) != report['selection_sha256']
                or digest(ledger) != report['source_ledger_sha256']):
            raise ValueError('Frozen census selection/source identity mismatch')
        if len(load_candidates(selection)) != report['summary']['pixel_QC_pass']:
            raise ValueError('Census count disagreement')
        return selection, ledger
    raise ValueError('Unknown local generation catalog')


def generate(task_root, cache, output, commit, num_samples=None, catalog='validation'):
    selection_path, ledger_path = catalog_paths(task_root, catalog)
    ledger = json.loads(ledger_path.read_text())
    selection_sha, ledger_sha = digest(selection_path), digest(ledger_path)
    candidates = choose(load_candidates(selection_path), num_samples)
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink():
        raise ValueError('Output root cannot be symlink')
    result = {'status': 'LOCAL_CANONICAL_PREPARATION_ONLY', 'pipeline_commit': commit,
              'processed': 0, 'skipped': 0, 'cloud_writes': 0, 'formal_validation_samples': 0, 'samples': []}
    for c in candidates:
        sample_id = f'{TASK_ID}_{TASK_NAME}_{c["ordinal"]:09d}'
        dest = output / sample_id
        if dest.exists() or dest.is_symlink():
            meta = verify_existing(dest, commit, c, selection_sha, ledger_sha, PROMPT)
            result['skipped'] += 1
        else:
            seq = Sequence(c['sequence'], cache, ledger)
            case = inspect(seq, c['mother'], c['start'], c['end'])
            assert case['visibility_min'] >= 60, 'Lineage too dark to review'
            assert case['first_frame_unrelated_distance'] > 28, 'Ambiguous first-frame reference'
            distances = [float(np.hypot(a['x']-b['x'], a['y']-b['y']))
                         for f in case['frames'] for j,a in enumerate(f['marks']) for b in f['marks'][j+1:]]
            assert distances and min(distances) >= 23, 'Severe circle overlap'
            if catalog == 'hela-census':
                from .census import marker_is_connected
                if not all(marker_is_connected(seq.frame(f['source_frame'])[1], ident)
                           for f in case['frames'] for ident in f['active_ids']):
                    raise ValueError('Census query has a disconnected official TRA marker')
            with tempfile.TemporaryDirectory(prefix='task530-sample-', dir=output.parent) as staging:
                sample = Path(staging) / sample_id
                (sample / 'reference').mkdir(parents=True)
                inputs, targets = [], []
                for record in case['frames']:
                    raw, _, _ = seq.frame(record['source_frame'])
                    gray = gray_image(raw, case['contrast_low_high'])
                    inputs.append(marked(gray, []))
                    targets.append(marked(gray, record['marks']))
                encode_video(sample / 'input_video.mp4', inputs)
                encode_video(sample / 'target_video.mp4', targets)
                reference = sample / 'reference/query.png'
                assert cv2.imwrite(str(reference), targets[0])
                (sample / 'prompt.txt').write_text(PROMPT + '\n')
                media = {role: {'file': f'{role}_video.mp4', 'width': 1100, 'height': 700,
                                'fps': FPS, 'num_frames': case['frame_count']} for role in ('input','target')}
                payload = {name: digest(sample / name) for name in ('input_video.mp4','target_video.mp4','prompt.txt','reference/query.png')}
                native_id = f"{c['sequence']}:mother-{c['mother']}:frames-{c['start']}-{c['end']}"
                meta = {
                    'schema_version': '1.0', 'sample_id': sample_id,
                    'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'rv2v'},
                    'source': {'dataset': 'CTC_Fluo-N2DL-HeLa', 'split': 'training', 'sample_id': native_id,
                               'uri': 's3://__OMNI_TV2V_BUCKET__/raw/M-78_ctc_2d/Fluo-N2DL-HeLa/train/'},
                    'media': media,
                    'reference': {'directory': 'reference', 'assets': [
                        {'path': 'reference/query.png', 'mime_type': 'image/png', 'bytes': reference.stat().st_size,
                         'sha256': digest(reference), 'properties': {'width':1100,'height':700}}]},
                    'pipeline': {'name': PIPELINE_NAME, 'version': VERSION, 'commit': commit},
                    'optional': {'candidate': c, 'selection_sha256': selection_sha, 'source_ledger_sha256': ledger_sha,
                                 'source_ledger_repo_path': ledger_path.relative_to(task_root).as_posix(),
                                 'case': case, 'payload_sha256': payload, 'prompt': PROMPT,
                                 'source_split_group': f"Fluo-N2DL-HeLa/{c['sequence']}",
                                 'reference_input_frame_index': 0, 'reference_contains_future_labels': False,
                                 'timing': '6 fps display rate, not acquisition fps; complete contiguous source frames, no interpolation.',
                                 'position_semantics': 'Official TRA centroid; constant cyan location circle, not segmentation boundary.',
                                 'stage': 'local-canonical-preparation', 'full_scope': 'not established',
                                 'human_review': 'First four RV2V previews accepted by Owner; this canonical eight-unit bundle is not formally approved.'},
                    'identity': {'sample_fingerprint': ''},
                }
                if catalog == 'hela-census':
                    meta['optional'].update(
                        generation_catalog=catalog,
                        census_repo_path='config/hela-quality-census.json',
                        census_sha256=digest(task_root / 'config/hela-quality-census.json'),
                        full_scope='Proposed HeLa-only pixel-QC catalog; not authorized Full generation',
                        human_review='Local technical sample only; no Owner or Evaluator approval inferred.')
                meta['identity']['sample_fingerprint'] = compute_sample_fingerprint(meta)
                dump(sample / 'metadata.json', meta)
                validate_sample_directory(sample, expected_commit=commit)
                if dest.exists() or dest.is_symlink():
                    raise FileExistsError('Concurrent destination appeared; no overwrite')
                os.rename(sample, dest)
            result['processed'] += 1
        result['samples'].append({'sample_id': sample_id, 'fingerprint': meta['identity']['sample_fingerprint'], 'strata': c['strata']})
        print(f"SAMPLE {c['ordinal']}/{len(candidates)} processed={result['processed']} skipped={result['skipped']}", flush=True)
    return result
