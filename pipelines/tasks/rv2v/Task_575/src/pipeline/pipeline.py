"""Checksum-bound native panoptic conversion with strict resumable publishing."""
from __future__ import annotations

from contextlib import closing
import ctypes
import hashlib
import io
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image

from core.base import compute_sample_fingerprint, validate_metadata, validate_sample_directory
from .config import FPS, PROMPT, RAW_URI, ROOT, TASK_ID, TASK_NAME, VERSION
from .palette import CanonicalPalette, colorize, stable_interior
from .audit_palette import verify_palette
from .color_reference import ReferenceBuilder, REFERENCE_PATH, reference_asset, reference_bytes
from .audit_reference import verify_reference
from .source import canonical, load_inventory, sha256_file, source_group, write_new_json
from .source_errata import corrected_mask, correction_record


def code_snapshot():
    files = {}
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and (path.suffix in {'.py', '.json'} or path.name.startswith('requirements')):
            files[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    return hashlib.sha256(canonical(files)).hexdigest()


def producing_commit(repository):
    repository = Path(repository).resolve()
    ROOT.relative_to(repository)  # an unrelated clean checkout cannot attest this task
    actual_root = subprocess.check_output(['git', '-C', str(repository), 'rev-parse', '--show-toplevel'], text=True).strip()
    if Path(actual_root).resolve() != repository:
        raise ValueError('Producing repository must be its actual Git root')
    if subprocess.check_output(['git', '-C', str(repository), 'status', '--porcelain'], text=True):
        raise ValueError('Formal generation requires a completely clean repository')
    commit = subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'], text=True).strip()
    paths = []
    for path in ROOT.rglob('*'):
        if path.is_file() and (path.suffix in {'.py', '.json'} or path.name.startswith('requirements')):
            if path.is_symlink():
                raise ValueError('Producing source cannot be an external symbolic link')
            paths.append(path.relative_to(repository).as_posix())
    subprocess.run(['git', '-C', str(repository), 'ls-files', '--error-unmatch', '--', *paths],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return commit


def runtime_record():
    expected = {'numpy': '2.0.2', 'Pillow': '11.3.0', 'imageio-ffmpeg': '0.6.0'}
    actual = {name: importlib.metadata.version(name) for name in expected}
    if actual != expected or sys.version_info[:2] != (3, 9):
        raise ValueError('Runtime differs from the locked Python/package environment')
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('Formal/development media runtime must use locked Linux x86_64')
    if os.environ.get('IMAGEIO_FFMPEG_EXE'):
        raise ValueError('Use the locked wheel FFmpeg; environment override is forbidden')
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'packages': actual, 'dependency_lock_sha256': sha256_file(ROOT / 'requirements-linux-x86_64-py39.lock'),
            'ffmpeg_sha256': sha256_file(executable), 'ffmpeg_version': imageio_ffmpeg.get_ffmpeg_version()}


def source_frames(raw_root, row):
    source_id = row['source_id']
    dimensions = None
    for frame in row['frames']:
        rgb_path = Path(raw_root) / 'imgs' / source_id / (frame['stem'] + '.jpg')
        mask_path = Path(raw_root) / 'panomasks' / source_id / (frame['stem'] + '.png')
        rgb_bytes, mask_bytes = rgb_path.read_bytes(), mask_path.read_bytes()
        if hashlib.sha256(rgb_bytes).hexdigest() != frame['rgb_sha256']:
            raise ValueError('RGB differs from pinned archive: ' + rgb_path.name)
        if hashlib.sha256(mask_bytes).hexdigest() != frame['mask_sha256']:
            raise ValueError('Mask differs from pinned archive: ' + mask_path.name)
        with Image.open(io.BytesIO(rgb_bytes)) as rgb_image, Image.open(io.BytesIO(mask_bytes)) as mask_image:
            rgb = np.asarray(rgb_image.convert('RGB'))
            mask = np.asarray(mask_image)
        if rgb.shape[:2] != mask.shape or mask.dtype != np.uint16:
            raise ValueError('Image/mask geometry or native dtype mismatch')
        if dimensions is None:
            dimensions = rgb.shape
        if rgb.shape != dimensions or rgb.shape[0] % 2 or rgb.shape[1] % 2:
            raise ValueError('Changing or odd native dimensions cannot be encoded unchanged')
        yield rgb, corrected_mask(mask, source_id)


def inspect_source(raw_root, row):
    labels = set()
    count = 0
    palette = CanonicalPalette()
    reference = ReferenceBuilder(FPS)
    for rgb, mask in source_frames(raw_root, row):
        palette.observe(mask, row['frames'][count]['stem'])
        reference.observe(mask)
        labels.update(int(value) for value in np.unique(mask))
        height, width = mask.shape
        count += 1
    if count != len(row['frames']) or count == 0 or labels <= {0}:
        raise ValueError('Empty, incomplete or entirely unannotated source sequence')
    specification = palette.specification()
    return width, height, sorted(labels), specification, reference.build(specification)


class Encoder:
    def __init__(self, path, width, height, *, target=False):
        self.errors = tempfile.TemporaryFile()
        conversion = 'scale=in_range=pc:out_range=tv:out_color_matrix=bt709'
        if target:
            conversion += ':flags=area+accurate_rnd'
        quality = (['-qp', '1', '-qmin', '1', '-qmax', '1', '-x264-params', 'aq-mode=0:psy=0']
                   if target else ['-crf', '18'])
        self.process = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-n',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}',
            '-r', str(FPS), '-i', 'pipe:0', '-an',
            '-vf', conversion + ',format=yuv420p',
            '-c:v', 'libx264', '-profile:v', 'high', '-preset', 'slow' if target else 'veryfast', *quality,
            '-threads', '1', '-bf', '0', '-g', '5', '-keyint_min', '5', '-sc_threshold', '0',
            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
            '-color_range', 'tv', '-movflags', '+faststart', str(path),
        ], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.errors)

    def __enter__(self):
        return self

    def write(self, rgb):
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is not None:
                self.process.terminate()
            else:
                self.process.stdin.close()
            code = self.process.wait(timeout=120)
            self.errors.seek(0)
            error = self.errors.read().decode(errors='replace')
            if code and exc_type is None:
                raise ValueError('FFmpeg encode failed: ' + error)
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.errors.close()


def audit_media(directory, raw_root, row, width, height, palette):
    results = {}
    for role in ('input', 'target'):
        path = Path(directory) / (role + '_video.mp4')
        with closing(imageio_ffmpeg.read_frames(str(path), pix_fmt='rgb24', output_params=['-threads', '1'])) as reader:
            header = next(reader)
            if tuple(header['size']) != (width, height) or abs(header['fps'] - FPS) > 0.00001:
                raise ValueError('Encoded dimensions or FPS differ from native source')
            if header['codec'] != 'h264' or not header['pix_fmt'].startswith('yuv420p'):
                raise ValueError('Unexpected output codec or pixel format')
            error_sum = pixel_channels = core_count = core_bad = frames = 0
            for rgb, mask in source_frames(raw_root, row):
                data = next(reader, None)
                if data is None:
                    raise ValueError('Truncated encoded video')
                decoded = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
                expected = rgb if role == 'input' else colorize(mask, palette)
                difference = np.abs(decoded.astype(np.int16) - expected.astype(np.int16))
                error_sum += int(difference.sum())
                pixel_channels += difference.size
                if role == 'target':
                    interior = stable_interior(mask)
                    core_count += int(interior.sum())
                    core_bad += int(np.count_nonzero((difference.max(axis=2) > 3) & interior))
                frames += 1
            if next(reader, None) is not None or frames != len(row['frames']):
                raise ValueError('Extra/missing output frames')
            mae = error_sum / pixel_channels
            core_bad_fraction = core_bad / max(1, core_count)
            if mae > 8.0 or (role == 'target' and (core_count == 0 or core_bad_fraction > 0.001)):
                raise ValueError(f'{role} fidelity failure: MAE={mae}, interior_bad_fraction={core_bad_fraction}')
            if abs(header['duration'] - frames / FPS) > 0.021:
                raise ValueError('Encoded duration does not match native frame count')
            results[role] = {'frames': frames, 'width': width, 'height': height, 'fps': FPS,
                             'mean_absolute_rgb_error': mae, 'interior_pixels': core_count,
                             'interior_error_over_3_fraction': core_bad_fraction}
    return results


def metadata_for(row, width, height, labels, palette, reference, commit, snapshot, corrections=None):
    sample_id = f'{TASK_ID}_{TASK_NAME}_{row["index"]:09d}'
    metadata = {
        'schema_version': '1.0' if commit else 'task575-rv2v-development-preview/1',
        'sample_id': sample_id,
        'task': {'id': TASK_ID, 'name': TASK_NAME, 'modality': 'rv2v'},
        'source': {'dataset': 'VIPSeg_20220621', 'split': row['split'],
                   'sample_id': row['source_id'], 'uri': RAW_URI},
        'media': {role: {'file': role + '_video.mp4', 'width': width, 'height': height,
                         'fps': float(FPS), 'num_frames': len(row['frames'])} for role in ('input', 'target')},
        'reference': {'directory': 'reference', 'assets': [reference_asset(reference)]},
        'pipeline': {'name': TASK_NAME, 'version': VERSION},
        'optional': {'source_group': source_group(row['source_id']),
                     'frame_ids': [frame['stem'] for frame in row['frames']],
                     'native_panoptic_ids': labels,
                     'palette': palette,
                     'conditioning': {'reference_schema': reference['schema_version'],
                                      'object_count': len(reference['objects']),
                                      'background_category_count': len(reference['backgrounds']),
                                      'additional_source_exclusions': 0},
                     'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(),
                     'source_pair_sha256': hashlib.sha256(canonical(row['frames'])).hexdigest()},
    }
    if corrections:
        metadata['optional']['source_corrections'] = corrections
    if commit:
        metadata['pipeline']['commit'] = commit
    else:
        metadata['pipeline']['code_snapshot_sha256'] = snapshot
    metadata['identity'] = {'sample_fingerprint': compute_sample_fingerprint(metadata)}
    if commit:
        validate_metadata(metadata, sample_id=sample_id, expected_commit=commit)
    return metadata


def rename_new(source, destination):
    """Linux atomic no-replace rename; fail closed on unsupported platforms."""
    library = ctypes.CDLL(None, use_errno=True)
    rename = getattr(library, 'renameat2', None)
    if rename is None:
        raise RuntimeError('Atomic no-replace publication requires Linux renameat2')
    result = rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1)
    if result != 0:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number), str(destination))


def produce(row, raw_root, output_root, report_root, commit, snapshot, inventory_sha):
    width, height, labels, palette, reference = inspect_source(raw_root, row)
    palette_audit = verify_palette((mask for _, mask in source_frames(raw_root, row)),
                                  [f['stem'] for f in row['frames']], palette)
    reference_audit = verify_reference((mask for _, mask in source_frames(raw_root, row)), palette, reference)
    corrections = correction_record(raw_root, row)
    expected = metadata_for(row, width, height, labels, palette, reference, commit, snapshot, corrections)
    sample_id = expected['sample_id']
    output_root, report_root = Path(output_root), Path(report_root)
    output_root.mkdir(parents=True, exist_ok=True)
    report_root.mkdir(parents=True, exist_ok=True)
    lock = report_root / (sample_id + '.lock')
    lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(lock_fd)
    destination = output_root / sample_id
    receipt_path = report_root / (sample_id + '.json')
    metadata_name = 'metadata.json' if commit else 'preview.json'
    names = {'input_video.mp4', 'target_video.mp4', 'prompt.txt', metadata_name}
    payload_names = names | {REFERENCE_PATH}
    try:
        if destination.exists():
            if (destination.is_symlink() or not destination.is_dir()
                    or {p.name for p in destination.iterdir()} != names | {'reference'}
                    or any(p.is_symlink() for p in destination.rglob('*'))
                    or {p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()} != payload_names):
                raise ValueError('Existing sample is incomplete or has extra files')
            actual = json.loads((destination / metadata_name).read_text())
            if actual != expected or (destination / 'prompt.txt').read_bytes() != PROMPT.encode():
                raise ValueError('Existing sample metadata or prompt differs')
            if commit:
                validate_sample_directory(destination, expected_commit=commit)
            receipt = json.loads(receipt_path.read_text())
            if receipt.get('status') != 'PASS' or receipt.get('code_snapshot_sha256') != snapshot:
                raise ValueError('Existing sample lacks a matching successful audit')
            if receipt.get('inventory_sha256') != inventory_sha:
                raise ValueError('Existing sample belongs to a different source inventory')
            if receipt.get('palette_audit') != palette_audit:
                raise ValueError('Existing sample lacks a matching unique-palette audit')
            if receipt.get('reference_audit') != reference_audit or (destination / REFERENCE_PATH).read_bytes() != reference_bytes(reference):
                raise ValueError('Existing sample lacks matching Reference input and grounding audit')
            if set(receipt.get('files', {})) != payload_names:
                raise ValueError('Existing receipt has a different payload inventory')
            for name in payload_names:
                if not (destination / name).stat().st_size or sha256_file(destination / name) != receipt['files'][name]['sha256']:
                    raise ValueError('Existing payload hash mismatch')
            return {'sample_id': sample_id, 'action': 'skipped', 'audit': receipt}
        if receipt_path.exists():
            raise ValueError('Orphaned audit receipt; inspect without overwriting')
        temporary = Path(tempfile.mkdtemp(prefix='.partial-' + sample_id + '-', dir=output_root))
        with Encoder(temporary / 'input_video.mp4', width, height) as input_encoder, \
             Encoder(temporary / 'target_video.mp4', width, height, target=True) as target_encoder:
            for rgb, mask in source_frames(raw_root, row):
                input_encoder.write(rgb)
                target_encoder.write(colorize(mask, palette))
        (temporary / 'prompt.txt').write_bytes(PROMPT.encode())
        (temporary / 'reference').mkdir()
        (temporary / REFERENCE_PATH).write_bytes(reference_bytes(reference))
        write_new_json(temporary / metadata_name, expected)
        media_audit = audit_media(temporary, raw_root, row, width, height, palette)
        files = {name: {'sha256': sha256_file(temporary / name), 'bytes': (temporary / name).stat().st_size}
                 for name in sorted(payload_names)}
        if commit:
            # The staging name is deliberately temporary; validate metadata and assets here,
            # then validate the canonical directory identity immediately after publication.
            validate_metadata(expected, sample_id=sample_id, expected_commit=commit)
        receipt = {'schema': 'task575-rv2v-sample-audit/1', 'status': 'PASS', 'sample_id': sample_id,
                   'preview_only': commit is None, 'producing_commit': commit,
                   'code_snapshot_sha256': snapshot, 'inventory_sha256': inventory_sha,
                   'files': files, 'media_audit': media_audit, 'palette_audit': palette_audit,
                   'reference_audit': reference_audit}
        # Audit is written last; an interruption between publication and receipt fails closed on resume.
        rename_new(temporary, destination)
        if commit:
            validate_sample_directory(destination, expected_commit=commit)
        write_new_json(receipt_path, receipt)
        return {'sample_id': sample_id, 'action': 'generated', 'audit': receipt}
    finally:
        lock.unlink()


def run(args):
    for name in ('raw_root', 'inventory', 'output_root', 'report_root'):
        if not getattr(args, name):
            raise ValueError('Missing argument/environment: ' + name)
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError('--num-samples must be positive')
    if args.num_samples is not None and args.source_id:
        raise ValueError('Choose first-N or explicit source IDs, not both')
    protected_root = ROOT if args.preview else Path(args.repository).resolve()
    for directory in (Path(args.output_root).resolve(), Path(args.report_root).resolve()):
        if protected_root == directory or protected_root in directory.parents:
            raise ValueError('Generated files must remain outside the task repository')
    if Path(args.output_root).resolve() == Path(args.report_root).resolve():
        raise ValueError('Payload and audit roots must be separate')
    runtime = runtime_record()
    inventory = load_inventory(args.inventory)
    rows = inventory['candidates']
    if args.source_id:
        requested = set(args.source_id)
        if len(requested) != len(args.source_id):
            raise ValueError('Duplicate source selection')
        rows = [row for row in rows if row['source_id'] in requested]
        if {row['source_id'] for row in rows} != requested:
            raise ValueError('Selection contains an excluded or unknown source')
    elif args.num_samples is not None:
        if args.num_samples > len(rows):
            raise ValueError('--num-samples exceeds fixed census')
        rows = rows[:args.num_samples]
    commit = None if args.preview else producing_commit(args.repository)
    snapshot = code_snapshot()
    result = []
    inventory_sha = sha256_file(args.inventory)
    for row in rows:
        record = produce(row, args.raw_root, args.output_root, args.report_root, commit, snapshot, inventory_sha)
        result.append(record)
        print(json.dumps({'sample_id': record['sample_id'], 'action': record['action']}), flush=True)
    if code_snapshot() != snapshot:
        raise ValueError('Producing source code changed during generation')
    if commit and producing_commit(args.repository) != commit:
        raise ValueError('Producing repository changed during generation')
    return {'schema': 'task575-rv2v-development-run/1' if args.preview else 'task575-rv2v-generation-audit/1',
            'preview_only': args.preview, 'producing_commit': commit,
            'runtime': runtime,
            'code_snapshot_sha256': snapshot, 'inventory_sha256': inventory_sha,
            'candidate_count': len(inventory['candidates']), 'selected_count': len(rows),
            'generated': sum(r['action'] == 'generated' for r in result),
            'skipped': sum(r['action'] == 'skipped' for r in result),
            'samples': result}
