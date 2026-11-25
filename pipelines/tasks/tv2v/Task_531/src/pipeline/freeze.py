"""Freeze completed source-audit candidates and retain exact private Raw assets.

This intake command publishes no Validation or Final sample. It requires a complete
media census and is separate from the standard sample generator.
"""
from __future__ import annotations
import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
from pathlib import Path
import boto3
from core.media import sha256
from . import census
from .config import RAW_PREFIX


def retain(path: Path, suffix: str, s3) -> dict:
    digest = sha256(path)
    key = RAW_PREFIX + 'source_assets/' + digest + '/payload' + suffix
    try:
        with path.open('rb') as stream:
            response = s3.put_object(Bucket='__OMNI_TV2V_BUCKET__', Key=key, Body=stream,
                                     IfNoneMatch='*', Metadata={'sha256': digest})
    except s3.exceptions.ClientError as error:
        if error.response['Error']['Code'] not in ('PreconditionFailed', '412'):
            raise
        response = s3.head_object(Bucket='__OMNI_TV2V_BUCKET__', Key=key)
    version = response['VersionId']
    if not version or version == 'null':
        raise ValueError('Raw versioning is required')
    body = s3.get_object(Bucket='__OMNI_TV2V_BUCKET__', Key=key, VersionId=version)['Body']
    observed, size = hashlib.sha256(), 0
    try:
        for chunk in body.iter_chunks(chunk_size=4*1024*1024):
            observed.update(chunk); size += len(chunk)
    finally:
        body.close()
    if observed.hexdigest() != digest or size != path.stat().st_size:
        raise ValueError('Raw exact-version readback failed')
    return {'key': key, 'version_id': version, 'sha256': digest, 'bytes': size}


def run(root: Path) -> dict:
    summary = json.loads((root / 'eligible_decode_census_summary.json').read_text())
    if summary['objects'] != 18203 or sum(summary['status_counts'].values()) != 18203:
        raise ValueError('Incomplete source media census')
    census.run(root)
    report = json.loads((root / 'candidate_qc_probe.json').read_text())
    if not report['complete_decode'] or report['decode_records'] != 18203 or report['counts'].get('audit_pending', 0):
        raise ValueError('Unresolved candidate audit')
    rows = json.loads((root / 'candidate_qc_probe_rows.json').read_text())
    members = {x['member']: x for x in json.loads((root / 'rgb0_members_retained.json').read_text())}
    parents = {}
    def find(x):
        parents.setdefault(x, x)
        while parents[x] != x:
            parents[x] = parents[parents[x]]; x = parents[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parents[max(a,b)] = min(a,b)
    hashes, dedup = {}, {}
    for row in rows:
        subject = row['session'].split('-')[0]; find(subject)
        for role in ('input', 'target'):
            digest = members[row[role + '_member']]['sha256']
            if digest in hashes: union(subject, hashes[digest])
            else: hashes[digest] = subject
        identity = [members[row['input_member']]['sha256'], members[row['target_member']]['sha256'],
                    row['input_start'], row['target_start'], row['frames']]
        sample_id = 'task531_' + hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()[:20]
        dedup.setdefault(sample_id, row)
    assets, digests = {}, {}
    calibrations = collections.defaultdict(list)
    for path in (root / 'calibration-verified').rglob('optim_params.txt'):
        calibrations[path.parent.name].append(path)
    for row in dedup.values():
        for role in ('input', 'target'):
            member = row[role + '_member']
            for name in (member, str(Path(member).with_suffix('.txt'))):
                path = root / 'rgb0-verified' / name
                if path in assets:
                    continue
                expected = members[name]
                digest = sha256(path)
                if path.stat().st_size != expected['bytes'] or digest != expected['sha256']:
                    raise ValueError('Acquired archive member identity changed')
                assets[path] = path.suffix; digests[path] = digest
        matches = calibrations[row['session']]
        if len(matches) != 1:
            raise ValueError('Ambiguous calibration source')
        row['_calibration_path'] = str(matches[0]); assets[matches[0]] = '.txt'
        if matches[0] not in digests:
            digests[matches[0]] = sha256(matches[0])
    # Content duplicates are retained once, including repeated calibration versions.
    unique = {}
    for path, suffix in assets.items(): unique.setdefault((digests[path], suffix), path)
    s3 = boto3.client('s3', region_name='us-east-2')
    def upload(item):
        (digest, suffix), path = item
        return (digest, suffix), retain(path, suffix, s3)
    refs = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        for key, ref in pool.map(upload, sorted(unique.items())):
            refs[key] = ref
            if len(refs) % 50 == 0:
                (root / 'source_freeze_progress.json').write_text(json.dumps({'retained_objects': len(refs), 'total': len(unique)}))
    candidates = []
    for sample_id, row in sorted(dedup.items()):
        subject = row['session'].split('-')[0]; group = find(subject)
        bucket = int(hashlib.sha256(('task531-subject-split-v1:' + group).encode()).hexdigest()[:8], 16) % 100
        value = {k: row[k] for k in ('session', 'sequence', 'input_member', 'target_member', 'target_camera', 'input_start', 'target_start', 'frames')}
        value.update(sample_id=sample_id, split='train' if bucket < 80 else 'validation' if bucket < 90 else 'test', split_group=group)
        for role in ('input', 'target'):
            path = root / 'rgb0-verified' / row[role + '_member']
            value[role] = refs[(digests[path], '.mp4')]
            value[role + '_sidecar'] = refs[(digests[path.with_suffix('.txt')], '.txt')]
        value['calibration'] = refs[(digests[Path(row['_calibration_path'])], '.txt')]
        value['quality'] = {k: row[k] for k in ('common_hand_fraction', 'background_chroma_median_difference', 'background_chroma_p95_difference', 'minimum_motion')}
        candidates.append(value)
    audit_refs = {}
    audit_names = ['rgb0_acquisition.json', 'rgb0_members_retained.json', 'timestamp_candidate_census.json',
                   'time_preselection_summary.json', 'time_eligible_pairs.json',
                   'eligible_decode_census_summary.json', 'dense_hand_projection_summary.json',
                   'candidate_qc_probe.json']
    for name in audit_names:
        audit_refs[name] = retain(root / name, '.json', s3)
    for name in ('eligible_decode_census.jsonl', 'dense_hand_projection_census.jsonl'):
        compressed = root / (name + '.gz')
        with (root / name).open('rb') as source, compressed.open('wb') as target:
            with gzip.GzipFile(filename='', mode='wb', fileobj=target, mtime=0) as stream:
                for chunk in iter(lambda: source.read(4*1024*1024), b''): stream.write(chunk)
        audit_refs[name + '.gz'] = retain(compressed, '.jsonl.gz', s3)
    index = {'schema_version': 'task531-candidates/1', 'count': len(candidates),
             'audit': audit_refs, 'candidates': candidates}
    data = (json.dumps(index, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    path = root / ('candidate-index-' + hashlib.sha256(data).hexdigest() + '.json')
    if path.exists():
        if path.read_bytes() != data: raise ValueError('Index collision')
    else: path.write_bytes(data)
    result = {'index': retain(path, '.json', s3), 'count': len(candidates),
              'raw_payload_objects': len(refs), 'raw_payload_bytes': sum(x['bytes'] for x in refs.values()),
              'deduplicated_windows': len(rows)-len(candidates),
              'split_counts': dict(collections.Counter(x['split'] for x in candidates)),
              'subject_components': {s: find(s) for s in sorted(parents)}, 'audit': audit_refs}
    (root / 'source_freeze_receipt.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-root', type=Path, required=True)
    run(parser.parse_args().audit_root)
