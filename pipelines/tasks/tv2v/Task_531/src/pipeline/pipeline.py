"""Real synchronized adjacent-camera windows with clean-commit provenance."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import importlib.metadata
import platform
import sys
from pathlib import Path
import numpy as np
import imageio_ffmpeg

from core.base import compute_sample_fingerprint, resolve_clean_commit
from core.media import FILES, publish_directory, validate_sample, write_once
from . import config
from .geometry import read_calibration, relative_view, prompt
from .sources import Sources


def timestamps(path: Path) -> np.ndarray:
    values = [re.fullmatch(r'frame_(\d+)_(\d+)', x) for x in path.read_text().splitlines()]
    if not values or not all(values):
        raise ValueError('Invalid timestamp sidecar')
    pairs = np.array([[int(x[1]), int(x[2])] for x in values], dtype=np.int64)
    if not np.array_equal(pairs[:,1], np.arange(len(pairs))) or np.any(np.diff(pairs[:,0]) <= 0):
        raise ValueError('Noncontiguous indices or nonmonotonic capture clock')
    return pairs[:,0]


def check_timing(a: np.ndarray, b: np.ndarray, i: int, j: int, n: int) -> dict:
    if not all(type(x) is int for x in (i, j, n)) or min(i, j) < 0 or not config.MIN_FRAMES <= n <= config.WINDOW_FRAMES:
        raise ValueError('Invalid frame window')
    ta, tb = a[i:i+n], b[j:j+n]
    if len(ta) != n or len(tb) != n:
        raise ValueError('Truncated source range')
    residual = np.abs(ta - tb)
    if residual.max() > config.TOLERANCE_US:
        raise ValueError('Source/target synchronization residual exceeded')
    for values in (ta, tb):
        dt = np.diff(values)
        if np.any((dt < 20000) | (dt > 45000)):
            raise ValueError('Capture interval discontinuity')
    # The frozen census also prevents repeated target frames between windows.
    return {'input_capture_us': [int(ta[0]), int(ta[-1])],
            'target_capture_us': [int(tb[0]), int(tb[-1])],
            'max_residual_us': int(residual.max())}


def encode(source: Path, destination: Path, start: int, count: int) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                    '-xerror', '-threads', '1', '-filter_threads', '1', '-i', str(source),
                    '-map', '0:v:0', '-an', '-sn', '-dn',
                    '-vf', f'trim=start_frame={start}:end_frame={start+count},settb=1/30,setpts=N',
                    '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p',
                    '-threads', '1', '-r', '30', '-enc_time_base', '1:30',
                    '-fps_mode', 'cfr', '-map_metadata', '-1',
                    '-fflags', '+bitexact', '-flags:v', '+bitexact', '-movflags', '+faststart',
                    str(destination)], check=True)


def metadata(row: dict, commit: str, timing: dict, view: dict) -> dict:
    source_id = f"{row['session']}/{row['sequence']:03d}"
    m = {'schema_version': '1.2', 'sample_id': row['sample_id'],
         'task': {'id': config.TASK_ID, 'name': config.TASK_NAME, 'modality': 'v2v'},
         'source': {'dataset': 'GigaHands', 'split': row['split'], 'sample_id': source_id,
                    'uri': 's3://__OMNI_TV2V_BUCKET__/' + row['input']['key']},
         'media': {role: {'file': f'{role}_video.mp4', 'width': config.WIDTH,
                         'height': config.HEIGHT, 'fps': config.FPS, 'num_frames': row['frames']}
                   for role in ('input', 'target')},
         'pipeline': {'name': config.PIPELINE_NAME, 'version': config.VERSION, 'commit': commit},
         'optional': {'input_camera': config.CAMERA_A, 'target_camera': row['target_camera'],
                      'input_frame_range': [row['input_start'], row['input_start'] + row['frames']],
                      'target_frame_range': [row['target_start'], row['target_start'] + row['frames']],
                      'capture': timing, 'relative_view': view,
                      'source_assets': {k: row[k] for k in ('input', 'target', 'input_sidecar', 'target_sidecar', 'calibration')},
                      'quality': row['quality']},
         'identity': {}}
    # Input camera is task-constant; keep the definition in README instead of optional.
    del m['optional']['input_camera']
    m['identity']['sample_fingerprint'] = compute_sample_fingerprint(m)
    return m


def validate_relationship(path: Path, expected: dict, instruction: str, commit: str) -> dict:
    result = validate_sample(path, commit)
    observed = json.loads((path / 'metadata.json').read_text())
    if observed != expected or (path / 'prompt.txt').read_text() != instruction:
        raise ValueError('Sample differs from frozen source/window/Prompt identity')
    a, b = observed['media']['input'], observed['media']['target']
    for field in ('width', 'height', 'fps', 'num_frames'):
        if a[field] != b[field]:
            raise ValueError('Task requires matching temporal and spatial media properties')
    if result['sha256']['input_video.mp4'] == result['sha256']['target_video.mp4']:
        raise ValueError('Identical videos cannot represent two distinct camera views')
    return result


def produce(row: dict, sources: Sources, output: Path, state: Path, commit: str) -> dict:
    sample_id = row['sample_id']
    if not re.fullmatch(r'task531_[0-9a-f]{20}', sample_id):
        raise ValueError('Unsafe sample ID')
    assets = {key: sources.fetch(row[key]) for key in ('input', 'target', 'input_sidecar', 'target_sidecar', 'calibration')}
    timing = check_timing(timestamps(assets['input_sidecar']), timestamps(assets['target_sidecar']),
                          row['input_start'], row['target_start'], row['frames'])
    view = relative_view(read_calibration(assets['calibration']), row['target_camera'])
    expected, instruction = metadata(row, commit, timing, view), prompt(view)
    destination, receipt = output / sample_id, state / (sample_id + '.json')
    if destination.exists() and receipt.exists():
        result = validate_relationship(destination, expected, instruction, commit)
        if result != json.loads(receipt.read_text()):
            raise ValueError('Existing output bytes changed; refusing overwrite')
        return {**result, 'action': 'skipped'}
    if receipt.exists():
        raise ValueError('Receipt exists without its sample')
    temporary_root = Path(tempfile.mkdtemp(prefix='task531-', dir=state))
    staging = temporary_root / sample_id
    staging.mkdir()
    try:
        for role in ('input', 'target'):
            encode(assets[role], staging / f'{role}_video.mp4', row[role + '_start'], row['frames'])
        write_once(staging / 'prompt.txt', instruction.encode())
        write_once(staging / 'metadata.json', (json.dumps(expected, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())
        result = validate_relationship(staging, expected, instruction, commit)
        if destination.exists():
            # Recover only an exact deterministic output left between rename and receipt creation.
            previous = validate_relationship(destination, expected, instruction, commit)
            if previous != result:
                raise ValueError('Unreceipted sample differs from deterministic regeneration')
            action = 'reconciled'
        else:
            publish_directory(staging, destination)
            action = 'generated'
        write_once(receipt, (json.dumps(result, indent=2) + '\n').encode())
        return {**result, 'action': action}
    finally:
        shutil.rmtree(temporary_root)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return parsed


def check_runtime() -> None:
    if platform.system() != 'Linux' or platform.machine() != 'x86_64' or sys.version_info[:2] != (3, 9):
        raise ValueError('Locked producer requires Linux x86_64 and Python 3.9')
    lock = Path(__file__).resolve().parents[2] / 'requirements.txt'
    for line in lock.read_text().splitlines():
        name, version = line.split('==')
        if importlib.metadata.version(name) != version:
            raise ValueError('Installed dependency differs from requirements.txt: ' + name)
    version = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), '-version'], text=True).splitlines()[0]
    if not version.startswith('ffmpeg version 7.0.2'):
        raise ValueError('Locked producer requires bundled FFmpeg 7.0.2')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=positive_int)
    parser.add_argument('--sample-ids', help='Comma-separated frozen candidate IDs for stratified Validation only')
    parser.add_argument('--output', type=Path, default=Path.home() / 'task531-output')
    parser.add_argument('--cache', type=Path, default=Path.home() / '.cache/task531/raw')
    parser.add_argument('--state', type=Path, default=Path.home() / '.cache/task531/state')
    args = parser.parse_args()
    if args.num_samples is not None and args.sample_ids:
        parser.error('--sample-ids and --num-samples are mutually exclusive')
    repository = Path(subprocess.check_output(['git', '-C', str(Path(__file__).parent), 'rev-parse', '--show-toplevel'], text=True).strip())
    commit = resolve_clean_commit(repository)
    if config.INDEX is None:
        raise ValueError('Formal generation blocked until full source census is sealed')
    check_runtime()
    roots = [args.output.resolve(), args.cache.resolve(), args.state.resolve()]
    if any(p.is_relative_to(repository) for p in roots) or len(set(roots)) != 3:
        raise ValueError('Use distinct output/cache/state paths outside the clean repository')
    if any(a.is_relative_to(b) for a in roots for b in roots if a != b):
        raise ValueError('Output/cache/state paths must not contain each other')
    for p in roots:
        p.mkdir(parents=True, exist_ok=True)
    output, cache, state = roots
    with (output.parent / ('.' + output.name + '.task531.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = Sources(cache)
        index = sources.index(config.INDEX)
        candidates = index['candidates']
        if args.sample_ids:
            ids = args.sample_ids.split(',')
            if len(ids) != len(set(ids)):
                raise ValueError('Duplicate requested sample ID')
            chosen = set(ids)
            candidates = [x for x in candidates if x['sample_id'] in chosen]
            if len(candidates) != len(ids):
                raise ValueError('Unknown frozen sample ID')
        elif args.num_samples is not None:
            candidates = candidates[:args.num_samples]
        results = []
        for row in candidates:
            if resolve_clean_commit(repository) != commit:
                raise ValueError('Producing checkout changed during generation')
            results.append(produce(row, sources, output, state, commit))
        if resolve_clean_commit(repository) != commit:
            raise ValueError('Producing checkout changed during generation')
        report = {'schema_version': 'task531-generation-report/1', 'commit': commit,
                  'index': config.INDEX, 'candidate_count': index['count'],
                  'selected_ids': [x['sample_id'] for x in candidates], 'results': results}
        digest = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
        report_path = state / ('run-' + digest + '.json')
        if not report_path.exists():
            write_once(report_path, (json.dumps(report, indent=2) + '\n').encode())
        print(json.dumps({'report': str(report_path), 'selected': len(results),
                          'actions': {name: sum(x['action'] == name for x in results)
                                      for name in ('generated', 'skipped', 'reconciled')}}))
