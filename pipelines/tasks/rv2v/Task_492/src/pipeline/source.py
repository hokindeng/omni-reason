"""Version-bound Raw acquisition and complete physical-archive rehearsal."""
import collections
import gzip
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time
import uuid
import boto3
from botocore.config import Config
from .config import BINDINGS_PATH, DATASET_REVISION, SPLITS, EXPECTED_SEQUENCES, RAW_BUCKET, RAW_PREFIX, TASK_ROOT
from .tracks import canonical_sample_id
from .util import identity, sha256, verify_file, write_json_new



def load_query_scope(frozen, path):
    """Validate the offline scope identically during generation and publication."""
    from .query_quality import QUALITY_CONTRACT, curation_bindings
    scope = json.loads(Path(path).read_text())
    digest = scope.pop('scope_digest')
    if (identity(scope) != digest or not scope['complete']
            or scope['quality_contract'] != QUALITY_CONTRACT
            or scope['quality_code_sha256'] != sha256(TASK_ROOT / 'src/pipeline/query_quality.py')
            or scope.get('curation_bindings') != curation_bindings()
            or scope['source_inventory_sha256'] != identity(frozen)
            or scope['source_window_count'] != frozen['exact_eligible_count']
            or len(scope['windows']) != scope['source_window_count']
            or sum(bool(row['accepted']) for row in scope['windows']) != scope['accepted_count']):
        raise ValueError('quality scope identity mismatch')
    return scope, digest


def member_kind(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('unsafe publisher archive path')
    if len(p.parts) >= 3 and p.parts[-2] == 'rgbs' and re.fullmatch(r'rgb_\d+\.(jpg|jpeg|png)', p.name, re.I):
        return p.parts[-3], 'rgb'
    if len(p.parts) >= 2 and p.name in ('anno.npz', 'annotations.npz', 'scene_info.json'):
        return p.parts[-2], p.name
    return None


class VerifiedParts(io.RawIOBase):
    """Read all publisher multipart bytes in order; check each full SHA at EOF."""
    def __init__(self, paths, records):
        super().__init__()
        self.pending = iter(zip(paths, records))
        self.current = None
        self.completed = []
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, target):
        while True:
            if self.current is None:
                item = next(self.pending, None)
                if item is None:
                    return 0
                path, self.record = item
                self.current = path.open('rb')
                self.digest, self.part_bytes = hashlib.sha256(), 0
            n = self.current.readinto(target)
            if n:
                self.digest.update(memoryview(target)[:n])
                self.part_bytes += n
                self.bytes_read += n
                return n
            self.current.close()
            self.current = None
            if self.part_bytes != self.record['bytes'] or self.digest.hexdigest() != self.record['sha256']:
                raise ValueError('physical Raw archive SHA mismatch: ' + self.record['key'])
            self.completed.append(self.record)

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


class Source:
    def __init__(self, cache, archive_root, bindings_path=BINDINGS_PATH, quality_scope_path=TASK_ROOT / "query_quality_scope.json"):
        self.cache = Path(cache).resolve()
        self.archive_root = Path(archive_root).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.archive_root.mkdir(parents=True, exist_ok=True)
        self.cache_lock = (self.cache / '.source-cache.lock').open('a')
        fcntl.flock(self.cache_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.s3 = boto3.client('s3', region_name='us-east-2', config=Config(retries={'mode': 'standard', 'max_attempts': 5}))
        self.frozen = json.loads(Path(bindings_path).read_text())
        if self.frozen.get('status') != 'FROZEN' or self.frozen.get('publisher_revision') != DATASET_REVISION:
            raise ValueError('complete source bindings are not frozen')
        self.bindings, self.indices, self.windows, self.members = {}, {}, {}, {}
        self.catalog = []
        for split in SPLITS:
            b = json.loads(self.fetch(self.frozen['splits'][split]).read_text())
            if b['split'] != split or not b['source_integrity_passed'] or b['summary']['sequences'] != EXPECTED_SEQUENCES[split]:
                raise ValueError('source census integrity failure: ' + split)
            reports = json.loads(self.fetch(b['files']['sequence_reports.json']).read_text())
            if len(reports) != EXPECTED_SEQUENCES[split]:
                raise ValueError('source sequence report count mismatch')
            for report in reports:
                for name, values in report['flag_values'].items():
                    allowed = {0, 1, 2} if name == 'visibilities' else {0, 1}
                    if not set(values) <= allowed:
                        raise ValueError('unknown publisher visibility flag values')
            self.bindings[split] = b
            self.indices[split] = json.loads(self.fetch(b['files']['source_index.json']).read_text())
            rows = [json.loads(line) for line in self.fetch(b['files']['windows.jsonl']).read_text().splitlines()]
            self.windows[split] = collections.defaultdict(list)
            for row in rows:
                self.windows[split][row['sequence']].append(row)
            self.members[split] = [json.loads(line) for line in self.fetch(b['files']['members.jsonl']).read_text().splitlines()]
            transitions = []
            names = set()
            for member in self.members[split]:
                if member['member'] in names:
                    raise ValueError('duplicate bound archive member')
                names.add(member['member'])
                if not transitions or transitions[-1] != member['sequence']:
                    transitions.append(member['sequence'])
            if len(transitions) != len(set(transitions)) or set(transitions) != set(self.indices[split]):
                raise ValueError('publisher sequence groups must be contiguous and complete')
            for row in sorted(rows, key=lambda w: (w['sequence'], w['run_index'], w['start'])):
                if row['reason'] == 'accepted':
                    self.catalog.append({**row, 'sample_id': '%08d' % (len(self.catalog) + 1)})
        lineage = json.loads(self.fetch(self.frozen['lineage']).read_text())
        if lineage.get('schema') != 'task492-source-lineage-audit/2' or not lineage['complete']:
            raise ValueError('unresolved source lineage audit')
        if lineage['eligible_windows_before_lineage'] != len(self.catalog):
            raise ValueError('pre-lineage census count mismatch')
        excluded_sequences = {(s['split'], s['sequence']) for s in lineage['excluded_sequences']}
        excluded_windows = {tuple(w['key']) for w in lineage['excluded_windows']}
        accepted = [c for c in self.catalog if (c['split'], c['sequence']) not in excluded_sequences
                    and (c['split'], c['sequence'], c['run_index'], c['start']) not in excluded_windows]
        member_maps = {split: {m['member']: m for m in self.members[split]} for split in SPLITS}
        group_splits = collections.defaultdict(set)
        rgb_digests = set()
        frame_splits = {}
        for ordinal, candidate in enumerate(accepted, start=1):
            split, sequence = candidate['split'], candidate['sequence']
            candidate['sample_id'] = '%08d' % ordinal
            candidate['group_id'] = lineage['source_group_ids'][split + '/' + sequence]
            group_splits[candidate['group_id']].add(split)
            rgb = self.indices[split][sequence]['rgb']
            hashes = [member_maps[split][rgb[str(i)]]['sha256'] for i in range(candidate['start'], candidate['end_exclusive'])]
            for digest in hashes:
                if digest in frame_splits and frame_splits[digest] != split:
                    raise ValueError('retained original RGB frame bytes cross splits')
                frame_splits[digest] = split
            candidate['ordered_rgb_member_digest'] = identity(hashes)
            if candidate['ordered_rgb_member_digest'] in rgb_digests:
                raise ValueError('retained exact duplicate RGB window')
            rgb_digests.add(candidate['ordered_rgb_member_digest'])
        if any(len(splits) != 1 for splits in group_splits.values()):
            raise ValueError('retained source group crosses official splits')
        self.catalog = accepted
        if len(accepted) != self.frozen['exact_eligible_count'] or len(accepted) != lineage['accepted_windows_observed']:
            raise ValueError('frozen full count mismatch')
        if identity(accepted) != lineage['candidates_digest']:
            raise ValueError('frozen ordered candidate inventory mismatch')
        for candidate in self.catalog:
            candidate['source_catalog_id'] = candidate['sample_id']
            candidate['sample_id'] = canonical_sample_id(candidate['sample_id'])
        self.raw_inventory_digest = identity(self.frozen)
        self.inventory_digest = self.raw_inventory_digest
        if quality_scope_path is not None:
            scope, digest = load_query_scope(self.frozen, quality_scope_path)
            rows = scope['windows']
            if len(rows) != len(self.catalog):
                raise ValueError('incomplete quality census')
            retained = []
            for candidate, row in zip(self.catalog, rows):
                if any(candidate[k] != row[k] for k in ['sample_id', 'split', 'sequence', 'start']):
                    raise ValueError('quality census order or source mismatch')
                if row['accepted']:
                    quality = {k: v for k, v in row.items() if k not in ['sample_id', 'split', 'sequence', 'start']}
                    retained.append({**candidate, 'quality_selection': quality})
            if len(retained) != scope['accepted_count'] or not retained:
                raise ValueError('quality scope accepted count mismatch')
            self.catalog = retained
            self.inventory_digest = identity({'raw': self.frozen, 'query_quality_scope': digest})
        self.variant_scope_digest = None
        if quality_scope_path is not None:
            from .query_variants import load_variant_scope, canonical_variant_id
            variants, variant_digest = load_variant_scope(scope, digest, TASK_ROOT / 'query_variant_scope.json')
            by_base = {row['sample_id']: row for row in variants['windows']}
            expanded = []
            for candidate in self.catalog:
                row = by_base[candidate['sample_id']]
                for variant in row['decision']['variants']:
                    expanded.append({**candidate,
                        'base_sample_id': candidate['sample_id'],
                        'sample_id': canonical_variant_id(candidate['sample_id'], variant['variant_index']),
                        'query_variant_index': variant['variant_index'],
                        'variant_maximum_sets': variants['maximum_sets'],
                        'variant_decision': row['decision']})
            self.catalog = expanded
            self.variant_scope_digest = variant_digest
            self.inventory_digest = identity({'raw': self.frozen, 'query_quality_scope': digest,
                                              'query_variant_scope': variant_digest})
        self.physical_receipts = []
        self.peak_observed_disk_used = shutil.disk_usage(self.cache).used

    def fetch(self, record):
        if record['bucket'] != RAW_BUCKET or not record['key'].startswith(RAW_PREFIX) or not record.get('version_id') or record['version_id'] == 'null':
            raise ValueError('source must bind a versioned Task_492 Raw object')
        dest = self.cache / 'controls' / record['sha256']
        if dest.exists():
            return verify_file(dest, record)
        dest.parent.mkdir(parents=True, exist_ok=True)
        response = self.s3.get_object(Bucket=record['bucket'], Key=record['key'], VersionId=record['version_id'])
        if response.get('VersionId') != record['version_id'] or response['ContentLength'] != record['bytes']:
            raise ValueError('exact Raw control VersionId mismatch')
        body = response['Body'].read()
        if len(body) != record['bytes'] or hashlib.sha256(body).hexdigest() != record['sha256']:
            raise ValueError('Raw control body mismatch')
        with dest.open('xb') as out:
            out.write(body)
        return dest

    def archives(self, split):
        records = self.bindings[split]['raw_objects']
        expected_names = ['train.tar.gz.part' + suffix for suffix in ('aa', 'ab', 'ac', 'ad')] if split == 'train' else [split + '.tar.gz']
        if [r['source_path'] for r in records] != expected_names:
            raise ValueError('physical archive part ordering mismatch')
        paths = []
        for record in records:
            if not record['exact_version_readback'] or record['bucket'] != RAW_BUCKET or not record['key'].startswith(RAW_PREFIX):
                raise ValueError('Raw source lacks exact-version readback')
            head = self.s3.head_object(Bucket=record['bucket'], Key=record['key'], VersionId=record['version_id'])
            if head.get('VersionId') != record['version_id'] or head['ContentLength'] != record['bytes']:
                raise ValueError('Raw source version drift')
            dest = self.archive_root / record['source_path']
            if not dest.exists():
                if shutil.disk_usage(self.archive_root).free < record['bytes'] + (12 << 30):
                    raise ValueError('insufficient archive disk reserve')
                temporary = dest.with_name(dest.name + '.' + uuid.uuid4().hex + '.partial')
                response = self.s3.get_object(Bucket=record['bucket'], Key=record['key'], VersionId=record['version_id'])
                with temporary.open('xb') as out:
                    for block in iter(lambda: response['Body'].read(8 << 20), b''):
                        out.write(block)
                verify_file(temporary, record)
                os.link(temporary, dest)
                temporary.unlink()
            if dest.is_symlink() or not dest.is_file() or dest.stat().st_size != record['bytes']:
                raise ValueError('physical Raw cache size/type mismatch')
            # Whole hashes are checked while the entire gzip stream is consumed.
            paths.append(dest)
        return paths, records

    def sequence_members(self, split, sequence):
        return [m for m in self.members[split] if m['sequence'] == sequence]

    def cached_sequence(self, split, sequence):
        root = self.cache / 'sequences' / split / sequence
        receipt = root / 'complete.json'
        if not receipt.exists():
            return None
        binding = json.loads(receipt.read_text())
        expected = self.sequence_members(split, sequence)
        if binding != {'members_digest': identity(expected), 'source_inventory_digest': self.raw_inventory_digest}:
            raise ValueError('source sequence cache binding mismatch')
        for m in expected:
            if m['kind'] != 'scene_info.json':
                verify_file(root / m['member'], m)
        return root

    def groups(self, split, wanted, audit_all=False):
        """Yield one bounded sequence at a time; consumers finish before eviction."""
        if not audit_all:
            cached = {s: self.cached_sequence(split, s) for s in wanted}
            if all(cached.values()):
                for sequence in sorted(cached):
                    yield sequence, cached[sequence]
                return
        split_started = time.monotonic()
        paths, records = self.archives(split)
        expected = {m['member']: m for m in self.members[split]}
        seen, group_seen = set(), set()
        current, staging = None, None
        root_parent = self.cache / 'stream'
        root_parent.mkdir(exist_ok=True)

        def finish(sequence, root):
            expected_names = {m['member'] for m in self.sequence_members(split, sequence)}
            if group_seen != expected_names:
                raise ValueError('incomplete source sequence: ' + sequence)
            return root

        with VerifiedParts(paths, records) as parts, io.BufferedReader(parts, 4 << 20) as joined, gzip.GzipFile(fileobj=joined) as unzipped:
            with tarfile.open(fileobj=unzipped, mode='r|', bufsize=1 << 20) as archive:
                for member in archive:
                    kind = member_kind(member.name)
                    if not member.isfile():
                        if kind is not None:
                            raise ValueError('non-regular relevant publisher member')
                        continue
                    if kind is None:
                        continue
                    sequence, category = kind
                    if member.name not in expected or member.name in seen:
                        raise ValueError('unknown/duplicate publisher member')
                    m = expected[member.name]
                    if (m['sequence'], m['kind'], m['size']) != (sequence, category, member.size):
                        raise ValueError('publisher member header drift')
                    if sequence != current:
                        if current is not None:
                            finish(current, staging)
                            if audit_all or current in wanted:
                                yield current, staging
                            self.finish_cache(split, current, staging, current in wanted)
                        current = sequence
                        staging = root_parent / uuid.uuid4().hex
                        staging.mkdir()
                        group_seen = set()
                    seen.add(member.name)
                    group_seen.add(member.name)
                    retain = category in ('anno.npz', 'annotations.npz') or (category == 'rgb' and sequence in wanted)
                    if retain and shutil.disk_usage(self.cache).free < member.size + (4 << 30):
                        raise ValueError('insufficient sequence cache reserve')
                    destination = staging / member.name
                    if retain:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        output = destination.open('xb')
                    else:
                        output = None
                    digest = hashlib.sha256()
                    size = 0
                    try:
                        with archive.extractfile(member) as source:
                            for block in iter(lambda: source.read(1 << 20), b''):
                                digest.update(block)
                                size += len(block)
                                if output:
                                    output.write(block)
                    finally:
                        if output:
                            output.close()
                    if size != m['size'] or digest.hexdigest() != m['sha256']:
                        raise ValueError('publisher member byte hash mismatch: ' + member.name)
                    if len(seen) % 10000 == 0:
                        print(json.dumps({'event': 'archive_progress', 'split': split, 'verified_members': len(seen),
                                          'compressed_bytes_read': parts.bytes_read}), flush=True)
                if current is not None:
                    finish(current, staging)
                    if audit_all or current in wanted:
                        yield current, staging
                    self.finish_cache(split, current, staging, current in wanted)
            while unzipped.read(8 << 20):
                pass
            while joined.read(8 << 20):
                pass
            if seen != set(expected) or len(parts.completed) != len(records):
                raise ValueError('incomplete physical archive rehearsal')
            self.physical_receipts.append({'split': split, 'raw_objects': parts.completed,
                'compressed_bytes_read': parts.bytes_read, 'verified_relevant_members': len(seen),
                'whole_archive_consumed': True, 'gzip_crc_verified': True,
                'elapsed_seconds_including_enumeration_and_selected_rendering': round(time.monotonic() - split_started, 6)})

    def finish_cache(self, split, sequence, staging, keep):
        if not keep:
            shutil.rmtree(staging)
            return
        target = self.cache / 'sequences' / split / sequence
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if self.cached_sequence(split, sequence) is None:
                raise ValueError('incomplete cache collision')
            shutil.rmtree(staging)
            return
        write_json_new(staging / 'complete.json', {'members_digest': identity(self.sequence_members(split, sequence)),
                                                  'source_inventory_digest': self.raw_inventory_digest})
        os.rename(staging, target)
        # Evict only this pipeline's completed sequence caches, after consumers
        # finish; archive inputs and output samples are never evicted here.
        cache_roots = sorted((self.cache / 'sequences').glob('*/*'), key=lambda p: p.stat().st_mtime_ns)
        sizes = {p: sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) for p in cache_roots}
        total = sum(sizes.values())
        for folder in cache_roots:
            if total <= (16 << 30):
                break
            if folder == target or not (folder / 'complete.json').is_file():
                continue
            receipt = json.loads((folder / 'complete.json').read_text())
            if receipt.get('source_inventory_digest') != self.raw_inventory_digest:
                raise ValueError('foreign source cache cannot be evicted')
            shutil.rmtree(folder)
            total -= sizes[folder]
        if total > (16 << 30):
            raise ValueError('one sequence exceeds the 16 GiB source cache budget')
