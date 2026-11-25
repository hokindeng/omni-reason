"""Bounded TFDS/RLDS ingest, complete census, deterministic generation and S3 audit."""
from __future__ import annotations

import base64
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request

from core.base import compute_sample_fingerprint, resolve_clean_commit, validate_metadata
from .config import BUCKET, CONFIG, PROMPT, RAW_PREFIX, TASK_ID, TASK_NAME, VERSION, INVENTORY_RECORD


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2).encode() + b'\n'
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'existing record differs: {path.name}')
        return
    with path.open('xb') as out:
        out.write(data)


def client():
    import boto3
    from botocore.config import Config
    return boto3.client('s3', region_name='us-east-2', config=Config(retries={'max_attempts': 5, 'mode': 'standard'}))


def put_verified(path, key, s3=None):
    """Create conditionally, or verify the exact current version without writing."""
    from botocore.exceptions import ClientError
    s3 = s3 or client()
    path = Path(path)
    expected = digest(path.read_bytes())
    created = False
    try:
        head = s3.head_object(Bucket=BUCKET, Key=key)
    except ClientError as error:
        if error.response['Error']['Code'] not in ('404', 'NoSuchKey', 'NotFound'):
            raise
        try:
            with path.open('rb') as body:
                result = s3.put_object(Bucket=BUCKET, Key=key, Body=body,
                                       IfNoneMatch='*', Metadata={'sha256': expected})
            created = True
            head = s3.head_object(Bucket=BUCKET, Key=key, VersionId=result['VersionId'])
        except ClientError as collision:
            if collision.response['Error']['Code'] not in ('PreconditionFailed', '412', 'ConditionalRequestConflict'):
                raise
            head = s3.head_object(Bucket=BUCKET, Key=key)
    version = head.get('VersionId')
    if not version or version == 'null' or head['ContentLength'] != path.stat().st_size:
        raise ValueError('S3 must be versioned and byte length must match')
    response = s3.get_object(Bucket=BUCKET, Key=key, VersionId=version)
    observed = hashlib.sha256()
    total = 0
    with response['Body'] as body:
        for block in iter(lambda: body.read(1024*1024), b''):
            observed.update(block)
            total += len(block)
    if observed.hexdigest() != expected or total != path.stat().st_size:
        raise ValueError(f'create-only collision/readback mismatch: {key}')
    return {'key': key, 'version_id': version, 'sha256': expected, 'bytes': total, 'created': created}


def read_pinned(record, destination):
    response = client().get_object(Bucket=BUCKET, Key=record['key'], VersionId=record['version_id'])
    with response['Body'] as body, Path(destination).open('xb') as out:
        for block in iter(lambda: body.read(1024*1024), b''):
            out.write(block)
    data = Path(destination).read_bytes()
    if len(data) != record['bytes'] or digest(data) != record['sha256']:
        raise ValueError('pinned Raw readback mismatch')


def ingest_object(obj, directory, s3):
    """GCS generation-pinned download, MD5+CRC32C, conditional S3 Put and exact GET."""
    import google_crc32c
    from botocore.exceptions import ClientError
    if int(obj['size']) > CONFIG['max_source_object_bytes']:
        raise ValueError('source object exceeds frozen shard memory/disk budget')
    if shutil.disk_usage(directory).free < CONFIG['minimum_free_disk_bytes']:
        raise ValueError('disk reserve reached')
    key = RAW_PREFIX + obj['name']
    destination = Path(directory) / obj['name'].rsplit('/', 1)[-1]
    try:
        head = s3.head_object(Bucket=BUCKET, Key=key)
    except ClientError as error:
        if error.response['Error']['Code'] not in ('404', 'NoSuchKey', 'NotFound'):
            raise
        head = None
    if head:
        version = head.get('VersionId')
        if not version or version == 'null':
            raise ValueError('existing Raw lacks VersionId')
        with s3.get_object(Bucket=BUCKET, Key=key, VersionId=version)['Body'] as response, destination.open('xb') as out:
            for block in iter(lambda: response.read(1024*1024), b''):
                out.write(block)
    else:
        for attempt in range(3):
            tmp = Path(directory) / f'.download-{digest(obj["name"].encode())[:12]}-{attempt}'
            try:
                with urllib.request.urlopen(obj['mediaLink'], timeout=120) as response, tmp.open('xb') as out:
                    for block in iter(lambda: response.read(1024*1024), b''):
                        out.write(block)
                os.link(tmp, destination)
                break
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    data = destination.read_bytes()
    if (len(data) != int(obj['size'])
            or base64.b64encode(hashlib.md5(data).digest()).decode() != obj['md5Hash']
            or base64.b64encode(google_crc32c.Checksum(data).digest()).decode() != obj['crc32c']):
        raise ValueError('publisher generation/checksum mismatch')
    record = put_verified(destination, key, s3)
    return {**record, 'upstream_name': obj['name'], 'generation': obj['generation'],
            'md5': obj['md5Hash'], 'crc32c': obj['crc32c']}


def init_reader():
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
    os.environ['TF_NUM_INTEROP_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    import tensorflow as tf
    import tensorflow_datasets as tfds
    return tf, tfds


def episode_stream(directory, shard):
    tf, tfds = init_reader()
    builder = tfds.builder_from_directory(str(directory))
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    dataset = tf.data.TFRecordDataset([str(shard)]).with_options(options)
    for index, serialized in enumerate(dataset):
        record = builder.info.features.deserialize_example(serialized)
        steps = next(iter(tfds.as_numpy(record['steps'].batch(10000))))
        yield index, steps


def motion_metrics(frames):
    """Measure visible changes, including long inactive runs, on native RGB."""
    import numpy as np
    if len(frames) < 2:
        raise ValueError('motion audit requires at least two observations')
    diff = np.abs(np.diff(frames.astype(np.int16), axis=0))
    threshold = CONFIG['target_motion']
    changed = (diff.max(axis=-1) >= threshold['pixel_channel_delta']).mean(axis=(1, 2))
    active = changed >= threshold['minimum_changed_pixel_fraction']
    longest = current = 0
    for value in active:
        current = 0 if value else current + 1
        longest = max(longest, current)
    return {'mean_absolute_rgb_change': float(diff.mean()),
            'unique_frames': len({hashlib.sha256(f.tobytes()).digest() for f in frames}),
            'transition_count': len(active),
            'active_transition_fraction': float(active.mean()),
            'longest_inactive_run': longest,
            'longest_inactive_run_fraction': longest / len(active)}


def target_has_visible_motion(metrics):
    threshold = CONFIG['target_motion']
    return (metrics['unique_frames'] >= CONFIG['minimum_unique_frames_per_half']
            and metrics['mean_absolute_rgb_change'] >= threshold['minimum_mean_absolute_rgb_change']
            and metrics['active_transition_fraction'] >= threshold['minimum_active_transition_fraction']
            and metrics['longest_inactive_run_fraction'] <= threshold['maximum_inactive_run_fraction'])


def inspect_episode(steps, record_index):
    import numpy as np
    pixels = steps['observation']['pixels']
    n = len(pixels)
    if pixels.dtype != np.uint8 or list(pixels.shape[1:]) != CONFIG['native_shape']:
        raise ValueError('unsupported native observation shape/dtype')
    if any(len(value) != n for key,value in steps.items() if key != 'observation'):
        raise ValueError('step field pairing length mismatch')
    if any(len(value) != n for value in steps['observation'].values()):
        raise ValueError('observation field pairing length mismatch')
    first = np.flatnonzero(steps['is_first']).tolist()
    last = np.flatnonzero(steps['is_last']).tolist()
    terminal = np.flatnonzero(steps['is_terminal']).tolist()
    valid_episode = first == [0] and last == [n-1] and not any(i != n-1 for i in terminal)
    physical = hashlib.sha256()
    for key,value in sorted(steps['observation'].items()):
        if key not in ('pixels', 'level_info'):
            physical.update(key.encode()); physical.update(value.tobytes())
    physical.update(steps['action'].tobytes())
    level = np.unique(steps['observation']['level_info']).tolist()
    row = {'record_index': record_index, 'step_count': n, 'first_indices': first,
           'last_indices': last, 'terminal_indices': terminal, 'level_info_values': level,
           'pixels_sha256': digest(pixels.tobytes()), 'physical_sha256': physical.hexdigest(),
           'valid_episode': valid_episode, 'windows': []}
    for k in range(CONFIG['max_windows_per_episode']):
        if n != CONFIG['episode_observations']:
            row['windows'].append({'k': k, 'accepted': False, 'reason': 'unexpected_episode_length'})
            continue
        start, cut, stop = (i * n // CONFIG['segments_per_episode'] for i in (k, k+1, k+2))
        window = pixels[start:stop]
        metrics = [motion_metrics(pixels[start:cut]), motion_metrics(pixels[cut:stop])]
        input_ok = (metrics[0]['mean_absolute_rgb_change'] >= CONFIG['minimum_mean_absolute_rgb_change']
                    and metrics[0]['unique_frames'] >= CONFIG['minimum_unique_frames_per_half'])
        reason = ('episode_boundary' if not valid_episode else
                  'stationary_or_low_motion_target' if not target_has_visible_motion(metrics[1]) else
                  'insufficient_input_motion' if not input_ok else 'accepted')
        row['windows'].append({'k': k, 'start': start, 'cut': cut, 'stop': stop,
                               'accepted': reason == 'accepted', 'reason': reason,
                               'motion': [m['mean_absolute_rgb_change'] for m in metrics],
                               'unique_frames': [m['unique_frames'] for m in metrics],
                               'motion_metrics': dict(zip(('input', 'target'), metrics)),
                               'pixels_sha256': digest(window.tobytes())})
    return row


def census_shard(job):
    scope, obj, work = job
    root = Path(work); receipt_path = root/'shards'/f'{scope["embodiment"]}-{scope["policy"]}-{obj["name"].rsplit("-",1)[-1]}.json'
    binding = digest(canonical({'object': obj, 'metadata': scope['metadata_objects'], 'config': CONFIG}))
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text())
        if saved['binding'] != binding:
            raise ValueError('census resume input/config drift')
        return saved
    started = time.monotonic(); s3 = client()
    with tempfile.TemporaryDirectory(prefix='shard-', dir=root/'cache') as tmp:
        objects = [ingest_object(o, tmp, s3) for o in scope['metadata_objects'] + [obj]]
        episodes = [inspect_episode(steps, index) for index, steps in episode_stream(tmp, Path(tmp)/obj['name'].rsplit('/',1)[-1])]
        if len(episodes) != obj['expected_records']:
            raise ValueError('TFRecord episode count differs from publisher shardLengths')
    result = {'binding': binding, 'embodiment': scope['embodiment'], 'policy': scope['policy'],
              'split': 'train', 'source_name': obj['name'], 'raw_objects': objects,
              'episodes': episodes, 'seconds': time.monotonic()-started}
    write_new_json(receipt_path, result)
    print('CENSUS_SHARD', scope['embodiment'], scope['policy'], obj['name'].rsplit('-',1)[-1], len(episodes), round(result['seconds'],2), flush=True)
    return result


def census(manifest_path, work, workers=4, limit=None):
    manifest = json.loads(Path(manifest_path).read_text())
    root = Path(work); (root/'cache').mkdir(parents=True, exist_ok=True)
    if not 1 <= workers <= CONFIG['maximum_workers']:
        raise ValueError('workers outside frozen resource envelope')
    if limit is not None and limit < 1:
        raise ValueError('shard-limit must be positive')
    jobs = []
    for scope in sorted(manifest['subsets'], key=lambda s:(s['embodiment'],s['policy'])):
        metadata_objects = [o for o in scope['objects'] if o['name'].endswith(('features.json','dataset_info.json'))]
        splits = scope['metadata']['dataset_info.json']['splits']
        if len(splits) != 1 or splits[0]['name'] != 'train':
            raise ValueError('publisher split drift')
        lengths = splits[0]['shardLengths']
        shards = sorted([o for o in scope['objects'] if '.tfrecord-' in o['name']], key=lambda o:o['name'])
        if len(shards) != len(lengths):
            raise ValueError('publisher shard inventory drift')
        for obj, count in zip(shards, lengths):
            jobs.append(({'embodiment':scope['embodiment'], 'policy':scope['policy'], 'metadata_objects':metadata_objects}, {**obj,'expected_records':int(count)}, str(root)))
    if limit is not None:
        jobs = jobs[:limit]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(census_shard, jobs))
    candidates = []; rejected = []; seen_pixels = set(); seen_physical = set(); seen_windows = set()
    for shard in results:
        # Transfer events belong in shard receipts, never in stable source identity.
        stable_objects = [{k:v for k,v in o.items() if k != 'created'} for o in shard['raw_objects']]
        raw = next(o for o in stable_objects if '.tfrecord-' in o['key'])
        for ep in shard['episodes']:
            duplicate = ep['pixels_sha256'] in seen_pixels or ep['physical_sha256'] in seen_physical
            seen_pixels.add(ep['pixels_sha256']); seen_physical.add(ep['physical_sha256'])
            for window in ep['windows']:
                identity = {'embodiment':shard['embodiment'], 'policy':shard['policy'], 'split':'train',
                            'source_name':shard['source_name'], 'record_index':ep['record_index'], 'k':window['k']}
                reason = window['reason']
                if duplicate:
                    reason = 'duplicate_trajectory'
                elif window.get('pixels_sha256') in seen_windows:
                    reason = 'duplicate_window'
                if reason != 'accepted':
                    rejected.append({**identity,'reason':reason}); continue
                seen_windows.add(window['pixels_sha256'])
                candidates.append({**identity, 'ordinal':len(candidates)+1, 'raw':raw,
                                   'metadata_objects':[o for o in stable_objects if '.tfrecord-' not in o['key']],
                                   'window':window, 'episode_pixels_sha256':ep['pixels_sha256'],
                                   'physical_sha256':ep['physical_sha256'], 'level_info_values':ep['level_info_values'],
                                   'step_count':ep['step_count']})
    from collections import Counter
    summary = {'complete': limit is None, 'shards':len(results), 'episodes':sum(len(s['episodes']) for s in results),
               'accepted_count':len(candidates), 'rejected_count':len(rejected),
               'rejections':dict(Counter(r['reason'] for r in rejected)),
               'accepted_by_subset':dict(Counter(f'{c["embodiment"]}/{c["policy"]}' for c in candidates)),
               'episode_lengths':dict(Counter(str(ep['step_count']) for s in results for ep in s['episodes'])),
               'source_manifest_sha256':digest(Path(manifest_path).read_bytes()), 'config':CONFIG,
               'production_status':'census only; no Final samples generated'}
    inventory = {'summary':summary, 'candidates':candidates, 'rejected':rejected}
    inventory['inventory_sha256'] = digest(canonical(inventory))
    write_new_json(root/('inventory.json' if limit is None else f'inventory-first-{limit}-shards.json'), inventory)
    print(json.dumps(summary), flush=True)
    return inventory


def load_inventory(path):
    inventory = json.loads(Path(path).read_text())
    identity = inventory.pop('inventory_sha256')
    if digest(canonical(inventory)) != identity:
        raise ValueError('inventory digest mismatch')
    inventory['inventory_sha256'] = identity
    if inventory['summary']['config'] != CONFIG:
        raise ValueError('inventory config differs from frozen generation contract')
    ordinals = [c['ordinal'] for c in inventory['candidates']]
    if ordinals != list(range(1, len(ordinals)+1)):
        raise ValueError('inventory ordinals must be contiguous')
    if inventory['summary']['accepted_count'] != len(ordinals):
        raise ValueError('inventory count differs from candidate rows')
    return inventory


def fetch_inventory(path):
    if INVENTORY_RECORD is None:
        raise ValueError('revised complete census has not yet been frozen; old inventory is superseded')
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if digest(path.read_bytes()) != INVENTORY_RECORD['sha256']:
            raise ValueError('existing inventory differs; refusing overwrite')
    else:
        with tempfile.TemporaryDirectory(prefix='.inventory-',dir=path.parent) as tmp:
            staged=Path(tmp)/'inventory.json'
            read_pinned(INVENTORY_RECORD,staged)
            os.link(staged,path)
    return load_inventory(path)


def choose_candidates(inventory, num_samples=None, selectors=None):
    if num_samples is not None and (isinstance(num_samples, bool) or num_samples < 1):
        raise ValueError('num-samples must be positive')
    if num_samples is not None and selectors is not None:
        raise ValueError('num-samples and selectors are mutually exclusive')
    candidates = inventory['candidates']
    if selectors is not None:
        wanted = set(selectors)
        if len(wanted) != len(selectors) or not wanted or not wanted <= {c['ordinal'] for c in candidates}:
            raise ValueError('selectors must be unique known global ordinals')
        return [c for c in candidates if c['ordinal'] in wanted]
    return candidates if num_samples is None else candidates[:num_samples]


def sample_id(candidate):
    return f'{TASK_ID}_{TASK_NAME}_{candidate["ordinal"]:09d}'


def metadata_for(candidate, commit):
    start, cut, stop = (candidate['window'][k] for k in ('start','cut','stop'))
    metadata = {
        'schema_version':'1.2', 'sample_id':sample_id(candidate),
        'task':{'id':TASK_ID,'name':TASK_NAME,'modality':'v2v'},
        'source':{'dataset':'DMC Vision Benchmark clean locomotion', 'split':candidate['split'],
                  'sample_id':f'{candidate["source_name"]}#record={candidate["record_index"]}',
                  'uri':f's3://{BUCKET}/{candidate["raw"]["key"]}'},
        'media':{role:{'file':f'{role}_video.mp4','width':64,'height':64,'fps':10.0,'num_frames':count}
                 for role, count in (('input', cut-start), ('target', stop-cut))},
        'pipeline':{'name':TASK_NAME,'version':VERSION,'commit':commit},
        'optional':{'embodiment':candidate['embodiment'],'policy':candidate['policy'],
                    'record_index':candidate['record_index'],'window_k':candidate['k'],
                    'input_observation_range':[start,cut], 'target_observation_range':[cut,stop],
                    'source_generation':candidate['raw']['generation'],
                    'raw_version_id':candidate['raw']['version_id'],'raw_sha256':candidate['raw']['sha256'],
                    'episode_pixels_sha256':candidate['episode_pixels_sha256'],
                    'physical_trajectory_sha256':candidate['physical_sha256'],
                    'window_pixels_sha256':candidate['window']['pixels_sha256']},
        'identity':{'sample_fingerprint':''},
    }
    metadata['identity']['sample_fingerprint'] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id(candidate), expected_commit=commit, require_1_2=True)
    return metadata


@lru_cache(maxsize=1)
def media_tools():
    import static_ffmpeg
    static_ffmpeg.add_paths()
    paths = [shutil.which(name) for name in ('ffmpeg','ffprobe')]
    expected = ('09a5bfd2e6db2140b82cd8d64cd9cd7811799200e3541ec8e797e6f51493d1ff',
                '8b95d17b473d12b99f7afa59b58e4d2cc8ab87ac5507cf07682004071ced9b4d')
    if any(path is None or digest(Path(path).read_bytes()) != sha for path,sha in zip(paths,expected)):
        raise ValueError('Linux x86_64 FFmpeg 5.0 binary differs from frozen runtime')
    return tuple(paths)


def encode(frames, destination):
    ffmpeg, _ = media_tools()
    config = CONFIG['codec']
    subprocess.run([ffmpeg,'-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','64x64',
                    '-r',str(CONFIG['presentation_fps']),'-i','pipe:0','-frames:v',str(len(frames)),
                    '-an','-c:v',config['encoder'],'-preset',config['preset'],'-crf',str(config['crf']),
                    '-pix_fmt',config['pixel_format'],'-threads','1','-fflags','+bitexact',
                    '-flags:v','+bitexact','-map_metadata','-1','-movflags','+faststart',
                    '-n',str(destination)], input=frames.tobytes(), check=True, capture_output=True)


def audit_sample(directory, candidate, commit, original=None):
    import numpy as np
    directory = Path(directory)
    expected = {'input_video.mp4','target_video.mp4','prompt.txt','metadata.json'}
    if {p.name for p in directory.iterdir()} != expected or any(not p.is_file() or p.stat().st_size == 0 for p in directory.iterdir()):
        raise ValueError('sample must contain exactly four nonempty regular files')
    metadata = json.loads((directory/'metadata.json').read_text())
    if metadata != metadata_for(candidate, commit) or (directory/'prompt.txt').read_bytes() != PROMPT.encode():
        raise ValueError('existing sample identity/commit/prompt differs')
    validate_metadata(metadata,sample_id=directory.name,expected_commit=commit,require_1_2=True)
    ffmpeg, ffprobe = media_tools()
    quality = {}
    decoded = []
    for i,role in enumerate(('input','target')):
        frame_count = metadata['media'][role]['num_frames']
        path = directory/f'{role}_video.mp4'
        info = json.loads(subprocess.check_output([ffprobe,'-v','error','-count_frames','-show_streams','-of','json',str(path)]))
        if len(info['streams']) != 1:
            raise ValueError('unexpected audio/auxiliary stream')
        stream = info['streams'][0]
        if (stream['width'],stream['height'],int(stream['nb_read_frames']),stream['avg_frame_rate']) != (64,64,frame_count,'10/1'):
            raise ValueError('media shape/time differs')
        data = subprocess.check_output([ffmpeg,'-v','error','-xerror','-i',str(path),'-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'])
        frames = np.frombuffer(data,dtype=np.uint8).reshape(frame_count,64,64,3)
        decoded.append(digest(data))
        unique_count=len({hashlib.sha256(frame.tobytes()).digest() for frame in frames})
        if unique_count < CONFIG['minimum_unique_frames_per_half']:
            raise ValueError('encoded clip lost required visible frame diversity')
        quality[role] = {'decoded_sha256':digest(data),'num_frames':len(frames),'unique_decoded_frames':unique_count}
        metrics = motion_metrics(frames)
        quality[role]['motion_metrics'] = metrics
        if role == 'target' and not target_has_visible_motion(metrics):
            raise ValueError('encoded target is stationary or has insufficient visible motion')
        if original is not None:
            cut = metadata['media']['input']['num_frames']
            source = original[:cut] if i == 0 else original[cut:]
            error = np.abs(frames.astype(np.int16)-source.astype(np.int16))
            # Quantify chroma-subsampling separately from additional lossy encoding.
            yuv=subprocess.check_output([ffmpeg,'-v','error','-f','rawvideo','-pix_fmt','rgb24',
                '-s','64x64','-i','pipe:0','-f','rawvideo','-pix_fmt','yuv420p','-threads','1','pipe:1'],input=source.tobytes())
            baseline=subprocess.check_output([ffmpeg,'-v','error','-f','rawvideo','-pix_fmt','yuv420p',
                '-s','64x64','-i','pipe:0','-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'],input=yuv)
            baseline=np.frombuffer(baseline,dtype=np.uint8).reshape(source.shape)
            extra=np.abs(frames.astype(np.int16)-baseline.astype(np.int16))
            chroma=np.abs(baseline.astype(np.int16)-source.astype(np.int16))
            quality[role].update({'mean_absolute_rgb_error':float(error.mean()),'p99_absolute_rgb_error':float(np.quantile(error,0.99))})
            quality[role].update({'chroma_baseline_mae':float(chroma.mean()),'chroma_baseline_p99':float(np.quantile(chroma,.99)),
                'additional_codec_mae':float(extra.mean()),'additional_codec_p99':float(np.quantile(extra,.99))})
            if (float(error.mean()) > 4 or float(np.quantile(error,.99)) > 48
                    or float(extra.mean()) > 2 or float(np.quantile(extra,.99)) > 12):
                raise ValueError(f'codec error exceeds frozen audit threshold: {quality[role]}')
    if decoded[0] == decoded[1]:
        raise ValueError('target accidentally equals input')
    return {'sample_id':directory.name,'files':{p.name:{'bytes':p.stat().st_size,'sha256':digest(p.read_bytes())}
                                               for p in sorted(directory.iterdir())}, 'quality':quality}


def generate_shard(job):
    candidates, output, cache, commit, s3_prefix = job
    output = Path(output); created = []; skipped = []; s3_records = []
    with tempfile.TemporaryDirectory(prefix='generate-',dir=cache) as tmp:
        directory = Path(tmp)
        if shutil.disk_usage(directory).free < CONFIG['minimum_free_disk_bytes']:
            raise ValueError('generation cache disk reserve reached')
        exemplar = candidates[0]
        for raw in exemplar['metadata_objects']+[exemplar['raw']]:
            read_pinned(raw,directory/raw['key'].rsplit('/',1)[-1])
        wanted = {c['record_index'] for c in candidates}
        for record_index,steps in episode_stream(directory,directory/exemplar['raw']['key'].rsplit('/',1)[-1]):
            if record_index not in wanted:
                continue
            observed = inspect_episode(steps,record_index)
            for c in [c for c in candidates if c['record_index']==record_index]:
                if observed['pixels_sha256'] != c['episode_pixels_sha256'] or observed['physical_sha256'] != c['physical_sha256']:
                    raise ValueError('episode lineage drift')
                if observed['windows'][c['k']] != c['window'] or not observed['windows'][c['k']]['accepted']:
                    raise ValueError('candidate no longer passes current source pairing/motion QC')
                start,stop=c['window']['start'],c['window']['stop']
                frames=steps['observation']['pixels'][start:stop]
                if digest(frames.tobytes()) != c['window']['pixels_sha256']:
                    raise ValueError('source window drift')
                destination=output/sample_id(c)
                if destination.exists():
                    report=audit_sample(destination,c,commit,frames); skipped.append(report)
                else:
                    if shutil.disk_usage(output).free < CONFIG['minimum_free_disk_bytes']:
                        raise ValueError('generation output disk reserve reached; retain completed samples and resume')
                    staging=directory/sample_id(c); staging.mkdir()
                    cut = c['window']['cut'] - start
                    encode(frames[:cut],staging/'input_video.mp4'); encode(frames[cut:],staging/'target_video.mp4')
                    (staging/'prompt.txt').write_bytes(PROMPT.encode())
                    write_new_json(staging/'metadata.json',metadata_for(c,commit))
                    report=audit_sample(staging,c,commit,frames)
                    # A complete sibling staging tree is published under a per-sample file lock.
                    # A crash never leaves a partly populated canonical sample directory.
                    import fcntl
                    lock_root=Path(cache)/'locks';lock_root.mkdir(exist_ok=True)
                    with (lock_root/(destination.name+'.lock')).open('a') as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        if destination.exists():
                            raise ValueError('concurrent sample creation detected; rerun to verify it')
                        with tempfile.TemporaryDirectory(prefix='.sample-',dir=output) as sibling:
                            candidate_dir=Path(sibling)/destination.name
                            shutil.copytree(staging,candidate_dir)
                            os.rename(candidate_dir,destination)
                    created.append(report)
                if s3_prefix:
                    prefix=s3_prefix.removeprefix('s3://'+BUCKET+'/')
                    s3_records.extend(put_verified(path,prefix+destination.name+'/'+path.name) for path in sorted(destination.iterdir()))
    observed_ids = [row['sample_id'] for row in created+skipped]
    if sorted(observed_ids) != sorted(sample_id(c) for c in candidates):
        raise ValueError('source enumeration did not produce every selected candidate')
    print('GENERATED_SHARD',exemplar['source_name'],len(created),len(skipped),flush=True)
    return {'created':created,'skipped':skipped,'s3_records':s3_records}


def generate(inventory_path, output, cache, repository, workers=4, num_samples=None, selectors=None, s3_prefix=None, rehearsal=False, scope='validation', full_authorized=False):
    inventory=load_inventory(inventory_path)
    if not rehearsal and (not inventory['summary']['complete'] or inventory['summary']['accepted_count'] < 1000):
        raise ValueError('formal generation requires a complete census and at least 1000 eligible samples')
    if not 1 <= workers <= CONFIG['maximum_workers']:
        raise ValueError('workers outside resource envelope')
    if scope not in ('validation','full'):
        raise ValueError('unknown generation scope')
    if scope == 'full' and (not full_authorized or rehearsal or selectors is not None):
        raise ValueError('Full requires current explicit authorization after merged dual-PASS Gate B, never rehearsal/selectors')
    expected_final=f's3://{BUCKET}/final/taxonomy/{TASK_ID}_{TASK_NAME}/'
    if s3_prefix and ((scope=='full' and s3_prefix!=expected_final) or
                      (scope=='validation' and not s3_prefix.startswith(f's3://{BUCKET}/validation/{TASK_ID}_{TASK_NAME}/'))):
        raise ValueError('S3 scope differs from exact Task namespace')
    if s3_prefix and not s3_prefix.endswith('/'):
        raise ValueError('S3 prefix must end with slash')
    commit=resolve_clean_commit(repository)
    if scope == 'full':
        subprocess.run(['git','-C',str(repository),'merge-base','--is-ancestor',commit,'origin/dev'],check=True)
    selected=choose_candidates(inventory,num_samples,selectors)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    groups={}
    for candidate in selected:
        groups.setdefault(candidate['source_name'],[]).append(candidate)
    jobs=[(group,str(output),str(cache),commit,s3_prefix) for group in groups.values()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=list(pool.map(generate_shard,jobs))
    summary={'producing_commit':commit,'inventory_sha256':inventory['inventory_sha256'],
             'selected_ordinals':[c['ordinal'] for c in selected],
             'created_count':sum(len(r['created']) for r in results),'skipped_count':sum(len(r['skipped']) for r in results),
             'results':results,'scope':'rehearsal' if rehearsal else scope}
    print(json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)
    return summary
