"""Read one exact existing Raw version; never upload or change shared Raw."""
import json
import math
import shutil
import statistics
import tarfile
from pathlib import Path, PurePosixPath

import boto3
from . import config as C
from .media import digest


def read_manifest():
    rows = json.loads(C.MANIFEST.read_text(encoding='utf-8'))
    names = [r['source_id'] for r in rows]
    if len(rows) != C.ACCEPTED_SOURCE_COUNT or names != sorted(set(names)):
        raise ValueError('frozen source allowlist count or unique source order mismatch')
    groups = [r['reviewed_event_group_sha256'] for r in rows]
    if len(set(groups)) != len(rows) or any(len(g) != 64 or any(c not in '0123456789abcdef' for c in g) for g in groups):
        raise ValueError('one unique reviewed event group per accepted source required')
    for row in rows:
        expected = f"oops_video/{row['official_split']}/{row['source_id']}.mp4"
        if row['member'] != expected or '..' in PurePosixPath(expected).parts:
            raise ValueError('invalid source member')
        times = row['worker_times_seconds']
        if len(times) != 3 or not all(math.isfinite(t) and 0 <= t < row['annotation_duration_seconds'] for t in times):
            raise ValueError('three valid failure votes required')
        tau = statistics.median(times)
        if tau != row['tau_seconds'] or max(times) - min(times) > C.MAX_FAILURE_VOTE_RANGE_SECONDS or tau < 2.5 or tau + 2.5 > row['annotation_duration_seconds']:
            raise ValueError('annotation window/agreement contract failed')
    return rows


def media_path(cache, row):
    return Path(cache) / 'candidate-media' / row['official_split'] / (row['source_id'] + '.mp4')


def prepare_sources(cache, rows):
    cache = Path(cache)
    annotations = cache / 'annotations/transition_times.json'
    if not annotations.exists() or any(not media_path(cache, row).exists() for row in rows):
        populate_cache(cache, rows)
    if digest(annotations) != C.ANNOTATION_SHA256:
        raise ValueError('official primary annotation hash mismatch')
    labels = json.loads(annotations.read_text())
    for row in rows:
        record = labels[row['source_id']]
        if record['t'] != row['worker_times_seconds'] or record['len'] != row['annotation_duration_seconds']:
            raise ValueError('frozen annotation differs from exact official primary record')
        path = media_path(cache, row)
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('cached source bytes differ; refusing repair/overwrite')


def populate_cache(cache, rows):
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / 'video_and_anns.tar.gz'
    if not archive.exists():
        temporary = cache / 'archive-download.partial'
        with temporary.open('xb') as output:
            response = boto3.client('s3').get_object(Bucket=C.RAW_BUCKET, Key=C.RAW_KEY, VersionId=C.RAW_VERSION)
            try:
                if response['ContentLength'] != C.RAW_BYTES or response['VersionId'] != C.RAW_VERSION:
                    raise ValueError('Raw object identity mismatch')
                for block in iter(lambda: response['Body'].read(8 * 1024 * 1024), b''):
                    output.write(block)
            finally:
                response['Body'].close()
        if digest(temporary) != C.RAW_SHA256:
            raise ValueError('full Raw archive checksum mismatch')
        temporary.rename(archive)
    if archive.stat().st_size != C.RAW_BYTES or digest(archive) != C.RAW_SHA256:
        raise ValueError('existing Raw archive is invalid; refusing overwrite')
    wanted = {row['member']: row for row in rows if not media_path(cache, row).exists()}
    with tarfile.open(archive, 'r|gz') as outer:
        for member in outer:
            if member.name == 'oops_dataset/annotations.tar.gz':
                with tarfile.open(fileobj=outer.extractfile(member), mode='r|gz') as inner:
                    for item in inner:
                        if item.name == 'annotations/transition_times.json' and not (cache / 'annotations/transition_times.json').exists():
                            dest = cache / 'annotations/transition_times.json'
                            dest.parent.mkdir(exist_ok=True)
                            with dest.open('xb') as out:
                                shutil.copyfileobj(inner.extractfile(item), out)
            elif member.name == 'oops_dataset/video.tar.gz' and wanted:
                with tarfile.open(fileobj=outer.extractfile(member), mode='r|gz') as inner:
                    for item in inner:
                        if item.name not in wanted:
                            continue
                        row = wanted.pop(item.name)
                        if not item.isfile() or item.size != row['bytes']:
                            raise ValueError('retained member type/size mismatch')
                        dest = media_path(cache, row)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        temporary = dest.with_suffix('.partial')
                        with temporary.open('xb') as out:
                            shutil.copyfileobj(inner.extractfile(item), out, 8 * 1024 * 1024)
                        if digest(temporary) != row['sha256']:
                            raise ValueError('retained member hash mismatch')
                        temporary.rename(dest)
                    if wanted:
                        raise ValueError('retained source missing from exact Raw archive')
