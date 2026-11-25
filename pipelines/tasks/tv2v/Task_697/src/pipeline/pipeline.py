"""OOPS! intentional-to-unintentional real-video continuation."""
import json
import tempfile
from pathlib import Path

from core.base import (TaskSample, compute_sample_fingerprint, resolve_clean_commit,
                       validate_sample, write_sample)
from . import config as C
from .media import audit_window, digest, encode_window, frame_ranges, probe
from .source import media_path, prepare_sources, read_manifest


def media_metadata(role, info):
    return dict(file=role + '_video.mp4', width=info['width'], height=info['height'],
                fps=info['fps'], num_frames=info['num_frames'])


def metadata(sample_id, row, info, ranges, outputs, commit):
    i, b, e = ranges
    optional = dict(raw_version_id=C.RAW_VERSION, archive_member=row['member'],
                    source_sha256=row['sha256'], official_split=row['official_split'],
                    source_lineage_group=C.LINEAGE_GROUP,
                    reviewed_event_group_sha256=row['reviewed_event_group_sha256'],
                    failure_votes_seconds=row['worker_times_seconds'],
                    failure_consensus_seconds=row['tau_seconds'],
                    failure_vote_range_seconds=max(row['worker_times_seconds']) - min(row['worker_times_seconds']),
                    annotation_duration_seconds=row['annotation_duration_seconds'],
                    source_frame_ranges=dict(input=[i, b], target=[b, e]),
                    source_pts_ranges_seconds=dict(input=[info['pts'][i], info['pts'][b]],
                                                   target=[info['pts'][b], info['pts'][e] if e < info['num_frames'] else info['pts_end']]))
    result = dict(schema_version='1.2', sample_id=sample_id,
                  task=dict(id=C.TASK_ID, name=C.TASK_NAME, modality='v2v'),
                  source=dict(dataset='OOPS!', split=C.DOWNSTREAM_SPLIT,
                              sample_id=row['source_id'], uri=C.RAW_URI),
                  media=dict(input=media_metadata('input', outputs['input']),
                             target=media_metadata('target', outputs['target'])),
                  pipeline=dict(name=C.PIPELINE_NAME, version=C.VERSION, commit=commit),
                  optional=optional)
    result['identity'] = dict(sample_fingerprint=compute_sample_fingerprint(result))
    return result


def verify_existing(directory, row, info, ranges, commit, cache):
    validate_sample(directory, expected_commit=commit, require_1_2=True)
    if set(p.name for p in directory.iterdir()) != {'input_video.mp4', 'target_video.mp4', 'prompt.txt', 'metadata.json'}:
        raise ValueError('unexpected file or directory in existing sample')
    if (directory / 'prompt.txt').read_text(encoding='utf-8') != C.PROMPT:
        raise ValueError('existing Prompt differs; refusing overwrite')
    source = media_path(cache, row)
    i, b, e = ranges
    outputs = {}; audits = {}
    for role, start, end in [('input', i, b), ('target', b, e)]:
        outputs[role], audits[role] = audit_window(source, directory / (role + '_video.mp4'), start, end, info)
    expected = metadata(directory.name, row, info, ranges, outputs, commit)
    actual = json.loads((directory / 'metadata.json').read_text())
    if actual != expected or (directory / 'metadata.json').read_text() != json.dumps(expected, ensure_ascii=False, indent=2) + '\n':
        raise ValueError('existing Metadata differs; refusing overwrite')
    return audits


def generate(repository, cache, output, num_samples=None, sample_indices=None):
    commit = resolve_clean_commit(repository)
    all_rows = read_manifest()
    if num_samples is None and sample_indices is None and len(all_rows) < C.MIN_FULL_SAMPLES:
        raise ValueError(f'Full requires at least {C.MIN_FULL_SAMPLES} distinct reviewed sources; '
                         f'only {len(all_rows)} are accepted. Use --num-samples for Validation.')
    if num_samples is not None and not 1 <= num_samples <= len(all_rows):
        raise ValueError('--num-samples must be between 1 and frozen accepted count')
    if sample_indices is not None:
        if num_samples is not None or not sample_indices or sample_indices != sorted(set(sample_indices)) or not all(1 <= i <= len(all_rows) for i in sample_indices):
            raise ValueError('Validation sample indices must be unique, ascending, in range, and exclusive of --num-samples')
        indexed_rows = [(i, all_rows[i - 1]) for i in sample_indices]
    else:
        indexed_rows = list(enumerate(all_rows if num_samples is None else all_rows[:num_samples], 1))
    rows = [row for _, row in indexed_rows]
    prepare_sources(cache, rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prepared = []
    for index, row in indexed_rows:
        name = f'{C.TASK_ID}_{C.TASK_NAME}_{index:06d}'
        source = media_path(cache, row)
        info = probe(source)
        if (info['width'], info['height']) != (row['width'], row['height']):
            raise ValueError('source geometry differs from frozen review')
        ranges = frame_ranges(info, row['tau_seconds'])
        if [ranges[0], ranges[1]] != row['input_frame_range'] or [ranges[1], ranges[2]] != row['target_frame_range']:
            raise ValueError('source PTS/frame ranges differ from reviewed release')
        directory = output / name
        existing = verify_existing(directory, row, info, ranges, commit, cache) if directory.exists() else None
        prepared.append((name, row, source, info, ranges, directory, existing))
    records = []
    for name, row, source, info, ranges, directory, existing in prepared:
        i, b, e = ranges
        if existing is not None:
            audits = existing; status = 'skipped-valid'
        else:
            with tempfile.TemporaryDirectory(prefix='task697-') as temporary:
                temp = Path(temporary); outputs = {}; audits = {}
                for role, start, end in [('input', i, b), ('target', b, e)]:
                    path = temp / (role + '_video.mp4')
                    encode_window(source, path, start, end, info)
                    outputs[role], audits[role] = audit_window(source, path, start, end, info)
                record = metadata(name, row, info, ranges, outputs, commit)
                write_sample(TaskSample(name, C.PROMPT, temp / 'input_video.mp4', temp / 'target_video.mp4', record), directory)
                validate_sample(directory, expected_commit=commit, require_1_2=True)
            status = 'generated'
        files = {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(directory.iterdir())}
        records.append(dict(sample_id=name, source_id=row['source_id'], status=status,
                            files=files, media_audit=audits))
        print(json.dumps(dict(sample_id=name, status=status)), flush=True)
    return dict(schema_version='task697-generation-audit/1', producing_commit=commit,
                accepted_count=len(all_rows), requested_count=len(rows), order='source_id Unicode ascending',
                selection_mode='explicit-validation-indices' if sample_indices is not None else 'first-N' if num_samples is not None else 'full',
                selected_manifest_indices=[i for i, _ in indexed_rows], selected_samples=records)
