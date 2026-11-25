"""Single Validation/Full-capable entry point with deterministic first-N semantics."""
import argparse
import collections
import concurrent.futures
import ctypes
import errno
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import time
import uuid

from core.base import compute_sample_fingerprint, validate_metadata, validate_sample_directory
from core.git import resolve_clean_commit
from .config import *
from .render import render_pair, probe_video, reference_bytes
from .source import Source
from .tracks import annotation_arrays, enumerate_windows, query_candidate
from .util import identity, sha256, verify_file, write_json_new

FILES = ('input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json', REFERENCE_PATH)


def runtime(ffmpeg, ffprobe):
    if sys.version_info[:3] != PYTHON_VERSION or platform.machine() != 'x86_64' or platform.system() != 'Linux':
        raise ValueError('formal generation requires pinned Linux x86_64 Python 3.9.25 runtime')
    versions = {}
    for line in (TASK_ROOT / 'requirements.txt').read_text().splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        name, expected = line.split('==')
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError('runtime dependency mismatch: ' + name)
        versions[name] = actual
    if sha256(ffmpeg) != FFMPEG_SHA256 or sha256(ffprobe) != FFPROBE_SHA256:
        raise ValueError('FFmpeg/ffprobe binary identity mismatch')
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': versions,
            'requirements_sha256': sha256(TASK_ROOT / 'requirements.txt'),
            'dependency_lock_sha256': sha256(TASK_ROOT / 'requirements.lock'),
            'ffmpeg_sha256': FFMPEG_SHA256, 'ffprobe_sha256': FFPROBE_SHA256}


def metadata_for(source, candidate, commit, reference):
    split, sequence = candidate['split'], candidate['sequence']
    index = source.indices[split][sequence]
    rgb = index['rgb']
    members = {m['member']: m for m in source.sequence_members(split, sequence)}
    frames = [members[rgb[str(i)]] for i in range(candidate['start'], candidate['end_exclusive'])]
    optional = {
        'query_points': [{'rank': i + 1, 'color_rgb': list(QUERY_COLORS[i]), 'xy': xy} for i, xy in enumerate(candidate['query_positions'])],
        'query_quality': candidate.get('query_quality'),
        'reference_frame_index': 0, 'scored_frame_start': 1, 'render_contract': RENDER_CONTRACT,
        'publisher_sequence': sequence, 'source_group_id': candidate['group_id'],
        'native_frame_start': candidate['start'], 'native_frame_end_exclusive': candidate['end_exclusive'],
        'window_ordinal': candidate['ordinal'],
        'selected_publisher_point_ids': candidate['selected_publisher_ids'],
        'selected_visible_frame_counts': candidate['visible_counts'],
        'eligible_track_count': candidate['eligible_tracks'],
        'reappearing_eligible_track_count': candidate['reappearing_eligible_tracks'],
        'annotation_member': index['annotation'][0]['member'],
        'annotation_sha256': index['annotation'][0]['sha256'],
        'rgb_members': [{'member': m['member'], 'sha256': m['sha256']} for m in frames],
    }
    if 'query_variant_index' in candidate:
        optional['base_window_sample_id'] = candidate['base_sample_id']
        optional['query_variant_index'] = candidate['query_variant_index']
        optional['query_variant_focus'] = candidate['query_quality']['selection_focus']
        optional['query_variant_pair_checks'] = candidate['variant_decision']['pair_checks']
    raw = source.frozen['splits'][split]
    metadata = {
        'schema_version': '1.0', 'sample_id': candidate['sample_id'],
        'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'rv2v'},
        'source': {'dataset': DATASET, 'split': split,
                   'sample_id': f"{sequence}/run-{candidate['run_index']}/frames-{candidate['start']}-{candidate['end_exclusive'] - 1}",
                   'uri': 's3://' + raw['bucket'] + '/' + raw['key']},
        'media': {role: {'file': role + '_video.mp4', 'width': WIDTH, 'height': HEIGHT,
                         'fps': FPS, 'num_frames': FRAME_COUNT} for role in ('input', 'target')},
        'reference': {'directory': 'reference', 'assets': [{'path': REFERENCE_PATH, 'mime_type': 'image/png', 'bytes': len(reference), 'sha256': hashlib.sha256(reference).hexdigest(), 'properties': {'width': WIDTH, 'height': HEIGHT}}]},
        'pipeline': {'name': PIPELINE_NAME, 'version': PIPELINE_VERSION, 'commit': commit},
        'optional': optional, 'identity': {'sample_fingerprint': ''}}
    metadata['identity']['sample_fingerprint'] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=candidate['sample_id'], expected_commit=commit)
    return metadata


def inspect_existing(folder, receipt_path, expected_metadata, ffprobe):
    validate_sample_directory(folder, expected_commit=expected_metadata['pipeline']['commit'])
    receipt = json.loads(receipt_path.read_text())
    if receipt['sample_fingerprint'] != expected_metadata['identity']['sample_fingerprint'] or receipt['producing_commit'] != expected_metadata['pipeline']['commit']:
        raise ValueError('existing sample producing/source identity mismatch')
    observed = json.loads((folder / 'metadata.json').read_text())
    validate_metadata(observed, sample_id=folder.name, expected_commit=receipt['producing_commit'])
    if observed != expected_metadata or (folder / 'prompt.txt').read_bytes() != PROMPT.encode():
        raise ValueError('existing sample metadata/prompt mismatch')
    for name in FILES:
        verify_file(folder / name, receipt['files'][name])
    for role in ('input', 'target'):
        probe_video(ffprobe, folder / (role + '_video.mp4'))
    return receipt


def rename_directory_new(source, destination):
    """Kernel-level no-replace, including an existing empty destination."""
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number), str(destination))


def generate_one(source, candidate, sequence_root, data, args, commit):
    sample_id = candidate['sample_id']
    output = args.output / sample_id
    receipt_path = args.audit_dir / 'samples' / (sample_id + '.json')
    lock_path = args.audit_dir / 'locks' / (sample_id + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    index = source.indices[candidate['split']][candidate['sequence']]
    candidate = query_candidate(data, candidate, index['sizes'][0])
    first_path = sequence_root / index['rgb'][str(candidate['start'])]
    reference = reference_bytes(first_path, candidate, index['sizes'][0])
    metadata = metadata_for(source, candidate, commit, reference)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists() or output.is_symlink():
            receipt = inspect_existing(output, receipt_path, metadata, args.ffprobe)
            return {'status': 'reused_verified', 'sample_id': sample_id, 'receipt': receipt}
        if receipt_path.exists():
            raise ValueError('orphan receipt collision: ' + sample_id)
        staging = args.output / ('.staging-' + sample_id + '-' + uuid.uuid4().hex)
        staging.mkdir()
        started = time.monotonic()
        try:
            index = source.indices[candidate['split']][candidate['sequence']]
            rgb_paths = [sequence_root / index['rgb'][str(i)] for i in range(candidate['start'], candidate['end_exclusive'])]
            media = render_pair(rgb_paths, data, candidate, index['sizes'][0], staging, args.ffmpeg, args.ffprobe)
            (staging / 'reference').mkdir()
            (staging / REFERENCE_PATH).write_bytes(reference)
            (staging / 'prompt.txt').write_bytes(PROMPT.encode())
            # Preserve the shared schema's canonical key order.
            with (staging / 'metadata.json').open('x', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.write('\n')
            validate_metadata(metadata, sample_id=sample_id, expected_commit=commit)
            receipt = {'schema': 'task492-sample-output/1', 'sample_id': sample_id,
                       'producing_commit': commit, 'source_inventory_digest': source.inventory_digest,
                       'sample_fingerprint': metadata['identity']['sample_fingerprint'],
                       'candidate': candidate, 'media': media,
                       'files': {name: {'bytes': (staging / name).stat().st_size, 'sha256': sha256(staging / name)} for name in FILES}}
            rename_directory_new(staging, output)
            write_json_new(receipt_path, receipt)
            return {'status': 'generated', 'sample_id': sample_id, 'elapsed_seconds': round(time.monotonic() - started, 6), 'receipt': receipt}
        except Exception:
            if staging.exists():
                # Preserve failed bytes for diagnosis, never replace canonical output.
                quarantine = args.audit_dir / 'quarantine'
                quarantine.mkdir(exist_ok=True)
                os.rename(staging, quarantine / staging.name)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('/srv/task492-generation/output'))
    parser.add_argument('--audit-dir', type=Path, default=Path('/srv/task492-generation/audit'))
    parser.add_argument('--source-cache', type=Path, default=Path('/srv/task492-generation/source-cache'))
    parser.add_argument('--archive-root', type=Path, default=Path('/srv/task492-generation/raw-archives'))
    parser.add_argument('--ffmpeg', type=Path, default=Path('/opt/task492-tools/ffmpeg'))
    parser.add_argument('--ffprobe', type=Path, default=Path('/opt/task492-tools/ffprobe'))
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--num-samples', type=int)
    selection.add_argument('--sample-ids', nargs='+')
    parser.add_argument('--audit-all-archives', action='store_true')
    args = parser.parse_args(argv)
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error('--num-samples must be positive')
    repository = TASK_ROOT.parents[2]
    commit = resolve_clean_commit(repository)
    runtime_receipt = runtime(args.ffmpeg, args.ffprobe)
    for name in ('output', 'audit_dir', 'source_cache', 'archive_root'):
        value = getattr(args, name).resolve()
        if value == repository or repository in value.parents:
            raise ValueError('generation/cache/audit paths must be outside the clean repository')
        setattr(args, name, value)
    if args.audit_dir == args.output or args.output in args.audit_dir.parents:
        raise ValueError('audit records must be outside the five-part payload root')
    args.output.mkdir(parents=True, exist_ok=True)
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + uuid.uuid4().hex[:12]
    started = time.monotonic()
    source = Source(args.source_cache, args.archive_root)
    catalog = source.catalog
    if args.sample_ids:
        if len(args.sample_ids) != len(set(args.sample_ids)) or not set(args.sample_ids) <= {c['sample_id'] for c in catalog}:
            parser.error('sample IDs must be unique members of the frozen candidate inventory')
        selected = [c for c in catalog if c['sample_id'] in args.sample_ids]
    else:
        selected = catalog[:args.num_samples] if args.num_samples else catalog
    groups = collections.defaultdict(list)
    for candidate in selected:
        groups[(candidate['split'], candidate['sequence'])].append(candidate)
    results, failures, enumeration, source_failures = [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for split in SPLITS:
            wanted = {sequence for part, sequence in groups if part == split}
            if not wanted and not args.audit_all_archives:
                continue
            try:
                for sequence, sequence_root in source.groups(split, wanted, args.audit_all_archives):
                    index = source.indices[split][sequence]
                    annotation = sequence_root / index['annotation'][0]['member']
                    scratch = args.source_cache / 'arrays' / uuid.uuid4().hex
                    with annotation_arrays(annotation, scratch, include_motion=True) as data:
                        source.peak_observed_disk_used = max(source.peak_observed_disk_used, shutil.disk_usage(args.source_cache).used)
                        windows = list(enumerate_windows(data, map(int, index['rgb']), *index['sizes'][0], split, sequence))
                        if windows != source.windows[split][sequence]:
                            raise ValueError('candidate enumeration drift: ' + split + '/' + sequence)
                        enumeration.append({'split': split, 'sequence': sequence, 'windows': len(windows),
                                            'accepted': sum(w['reason'] == 'accepted' for w in windows), 'windows_digest': identity(windows)})
                        print(json.dumps({'event': 'sequence_enumerated', **enumeration[-1], 'selected_for_output': len(groups[(split, sequence)])}), flush=True)
                        futures = {executor.submit(generate_one, source, c, sequence_root, data, args, commit): c for c in groups[(split, sequence)]}
                        for future in concurrent.futures.as_completed(futures):
                            c = futures[future]
                            try:
                                result = future.result()
                                results.append(result)
                                print(json.dumps({k: v for k, v in result.items() if k != 'receipt'}), flush=True)
                            except Exception as exc:
                                failure = {'sample_id': c['sample_id'], 'error': type(exc).__name__ + ': ' + str(exc), 'isolation': 'existing output preserved; independent samples continue'}
                                failures.append(failure)
                                print(json.dumps(failure), flush=True)
            except Exception as exc:
                completed = {r['sample_id'] for r in results} | {r['sample_id'] for r in failures}
                affected = [c['sample_id'] for c in selected if c['split'] == split and c['sample_id'] not in completed]
                for sample_id in affected:
                    failures.append({'sample_id': sample_id, 'error': type(exc).__name__ + ': ' + str(exc),
                                     'isolation': 'affected source split failed closed; other independent splits continue'})
                source_failures.append({'split': split, 'error': type(exc).__name__ + ': ' + str(exc),
                                        'affected_unfinished_samples': affected})
                print(json.dumps(source_failures[-1]), flush=True)
    if args.audit_all_archives and len(enumeration) != sum(EXPECTED_SEQUENCES.values()):
        source_failures.append({'error': 'whole-source rehearsal did not enumerate 159 sequences', 'observed': len(enumeration)})
    if len(results) + len(failures) != len(selected):
        raise ValueError('selected sample accounting mismatch')
    resolve_clean_commit(repository)
    resource_audit = {'peak_parent_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      'peak_child_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                      'peak_observed_disk_used_bytes': source.peak_observed_disk_used,
                      'disk_total_bytes': shutil.disk_usage(args.source_cache).total,
                      'cache_budget_bytes': 16 << 30,
                      'disk_sampling': 'at source initialization and after each sequence annotation mmap extraction; not continuous peak telemetry'}
    report = {'schema': 'task492-generation-audit/1', 'run_id': run_id, 'producing_commit': commit,
              'source_inventory_digest': source.inventory_digest, 'source_bindings': source.frozen,
              'runtime': runtime_receipt, 'resources': resource_audit, 'render_contract': RENDER_CONTRACT, 'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(),
              'candidate_order': 'train,val,test; lexicographic sequence; run index; native start frame',
              'first_n_semantics': 'prefix of all eligible candidates including already valid outputs; never advances on resume',
              'exact_full_eligible_count': len(catalog), 'selected_sample_ids': [c['sample_id'] for c in selected],
              'workers': args.workers, 'command': sys.argv,
              'enumerated_sequences': enumeration, 'physical_archive_rehearsal': source.physical_receipts,
              'elapsed_seconds': round(time.monotonic() - started, 6),
              'results': sorted(results, key=lambda r: r['sample_id']), 'failures': failures, 'source_failures': source_failures, 'passed': not failures and not source_failures}
    destination = args.audit_dir / ('run-' + run_id + '.json')
    write_json_new(destination, report)
    print(json.dumps({'audit': str(destination), 'passed': not failures and not source_failures, 'selected': len(selected), 'generated': sum(r['status'] == 'generated' for r in results), 'reused': sum(r['status'] == 'reused_verified' for r in results), 'failures': len(failures)}), flush=True)
    return 0 if not failures and not source_failures else 2


if __name__ == '__main__':
    raise SystemExit(main())
