"""Manifest-based selective transfer, integrity checking and resumable copies."""
from pathlib import Path
import json
import re
import urllib.parse
import urllib.request
from . import core, metadata


def download_index(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    core.require(output.parent == root, 'write the download manifest inside the dataset root')
    _, records = core.samples(root)
    paths = ['dataset.json', 'index.jsonl']
    for folder, md in records:
        paths += [folder.relative_to(root).as_posix() + '/' + name for name in [*md['assets'], 'metadata.json']]
    files = []
    for rel in sorted(paths):
        p = core.safe(root, rel)
        files.append({'path': rel, 'bytes': p.stat().st_size, 'sha256': metadata.sha_file(p),
                      'access': 'direct', 'source': {'kind': 'relative', 'path': rel}})
    manifest = {'schema': 'omni-download/1', 'asset_scope': 'user-selected dataset; this index grants no additional rights', 'files': files}
    core.put(output, core.canonical(manifest))
    return {'status': 'PASS', 'files': len(files), 'bytes': sum(x['bytes'] for x in files)}


def fetch(manifest, output, max_bytes=100_000_000, dry_run=False, profile=None,
          include_conditional=False, allow_local_http=False):
    manifest, output = Path(manifest), Path(output)
    data = metadata.load(manifest)
    core.require(data.get('schema') == 'omni-download/1' and isinstance(data.get('files'), list) and data['files'], 'invalid download manifest')
    core.require(type(max_bytes) is int and max_bytes > 0, 'positive transfer budget required')
    seen, selected, skipped = set(), [], []
    for f in data['files']:
        rel = metadata.path_name(f['path'])
        core.safe(output, rel)
        core.require(rel not in seen, 'duplicate download destination')
        seen.add(rel)
        core.require(type(f['bytes']) is int and f['bytes'] > 0 and isinstance(f['sha256'], str) and re.fullmatch(r'[a-f0-9]{64}', f['sha256']), 'invalid expected content identity')
        access = f['access']
        core.require(access in {'direct', 'conditional', 'official_only', 'pending'}, 'unknown access state')
        if access != 'direct' and not (access == 'conditional' and include_conditional):
            skipped.append({'path': rel, 'access': access}); continue
        source = f['source']
        core.require(source['kind'] in {'relative', 'https', 's3'}, 'unsupported transfer source')
        if source['kind'] == 'relative':
            metadata.path_name(source['path']); core.safe(manifest.parent, source['path'])
        if source['kind'] == 'https':
            parsed = urllib.parse.urlsplit(source['url'])
            core.require(parsed.scheme == 'https' or (allow_local_http and parsed.scheme == 'http' and parsed.hostname in {'127.0.0.1', 'localhost', '::1'}), 'HTTPS required (loopback HTTP only with explicit test option)')
            core.require(parsed.hostname and not parsed.username and not parsed.password, 'invalid URL authority')
        selected.append(f)
    total = sum(f['bytes'] for f in selected)
    core.require(total <= max_bytes, f'selected bytes {total} exceed budget {max_bytes}; select a smaller manifest or explicitly raise --max-bytes')
    if dry_run:
        return {'status': 'DRY_RUN', 'files': len(selected), 'bytes': total, 'skipped': skipped}
    downloaded, reused = 0, 0
    for f in selected:
        destination = core.safe(output, f['path'])
        if destination.exists():
            core.require(destination.is_file() and destination.stat().st_size == f['bytes'] and metadata.sha_file(destination) == f['sha256'], 'existing destination conflicts with manifest; use a new output directory')
            reused += 1; continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if f['source']['kind'] == 's3':
            from . import remote
            s3 = remote.client(profile)
            source = dict(f['source'])
            if not source.get('version_id'):
                head = s3.head_object(Bucket=source['bucket'], Key=source['key'])
                source['version_id'] = head.get('VersionId', 'null')
            remote.download(s3, source, output, f['path'],
                            f['bytes'], expected_sha=f['sha256'])
            downloaded += 1
            continue
        partial = core.safe(output, '.omni-transfer/' + f['sha256'] + '.part')
        partial.parent.mkdir(parents=True, exist_ok=True)
        if partial.exists():
            core.require(partial.is_file() and partial.stat().st_size == f['bytes'] and metadata.sha_file(partial) == f['sha256'], 'incomplete/conflicting .part retained; use a new directory or explicitly manage that file')
        else:
            source = f['source']
            if source['kind'] == 'relative':
                incoming = core.safe(manifest.parent, source['path']).open('rb')
            else:
                incoming = urllib.request.urlopen(source['url'], timeout=30)
                final = urllib.parse.urlsplit(incoming.geturl())
                core.require(final.scheme == 'https' or (allow_local_http and final.hostname in {'127.0.0.1', 'localhost', '::1'}), 'redirect changed permitted transfer scheme')
            with incoming, partial.open('xb') as stream:
                transferred = 0
                for chunk in iter(lambda: incoming.read(1024 * 1024), b''):
                    transferred += len(chunk)
                    core.require(transferred <= f['bytes'], 'response exceeds declared content length')
                    stream.write(chunk)
            core.require(partial.stat().st_size == f['bytes'] and metadata.sha_file(partial) == f['sha256'], 'download hash/size mismatch; partial retained, final file not installed')
        # Hard-link creation is atomic and cannot overwrite a concurrent writer.
        # The verified .part remains as resumable local evidence, sharing its bytes.
        destination.hardlink_to(partial)
        downloaded += 1
    return {'status': 'PASS', 'downloaded': downloaded, 'reused': reused, 'selected_bytes': total,
            'skipped': skipped, 'conditional_access': 'user-requested; transfer does not establish redistribution rights'}
